"""What was known about every asset at each session close, and the outcomes that forecasts are scored on."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

type Matrix = NDArray[np.float64]
type Compact = NDArray[np.float32]
type Mask = NDArray[np.bool_]
type Rows = NDArray[np.int64]
type Days = NDArray[np.datetime64]

HORIZONS = (1, 5, 21)  # sessions


class AssetKind(StrEnum):
    STOCK = "stock"
    ETF = "etf"


@dataclass(frozen=True, slots=True)
class Documents:
    """Text vectors, each one placed in the first session whose close already knew it."""

    row: Rows  # [E] increasing
    column: Rows  # [E]
    vectors: NDArray[np.float16]  # [E, D]
    encoder_cutoff: np.datetime64  # last day of the text that the encoder learned from


@dataclass(frozen=True, slots=True)
class Panel:
    """Axis 0 is the session, axis 1 the asset. Row t holds only what was known at `closes[t]`; NaN is not observed."""

    sessions: Days  # [T]
    closes: Days  # [T] instant of the close, UTC
    assets: tuple[str, ...]  # [N]
    symbols: tuple[str, ...]  # [N] last known symbol, the name that protocols and people use
    kinds: tuple[AssetKind, ...]  # [N]
    market: int  # column of the fund that stands for the whole market
    rank: NDArray[np.int16]  # [T, N] place by traded value in the quarter, 0 outside the universe
    variance: Matrix  # [T, N] daily total variance: overnight plus session
    returns: Matrix  # [T, N] log return from the previous close, with dividends and splits
    overnight: Matrix  # [T, N] part of that return up to the open
    dollar_volume: Matrix  # [T, N] close times volume, as traded
    quality: NDArray[np.uint16]  # [T, N] flags of `Quality`
    features: Mapping[str, Compact]  # name -> [T, N]
    documents: Mapping[str, Documents]
    version: str  # version of the tables

    @property
    def members(self) -> Mask:
        """[T, N] who was in the universe at each close.

        The columns also hold companies that enter later, and that they will enter is news. A model common to all assets
        learns from these rows only, and an average over the market counts only these assets.
        """
        funds = np.asarray([kind is AssetKind.ETF for kind in self.kinds])
        return np.where(funds, np.isfinite(self.variance), self.rank > 0)

    def until(self, last: int) -> "Panel":
        """The same panel as someone would have seen it at the close of row `last`."""
        end = last + 1
        documents = {
            name: replace(d, row=d.row[:k], column=d.column[:k], vectors=d.vectors[:k])
            for name, d in self.documents.items()
            for k in [int(np.searchsorted(d.row, end))]
        }
        return replace(
            self,
            sessions=self.sessions[:end],
            closes=self.closes[:end],
            rank=self.rank[:end],
            variance=self.variance[:end],
            returns=self.returns[:end],
            overnight=self.overnight[:end],
            dollar_volume=self.dollar_volume[:end],
            quality=self.quality[:end],
            features={name: values[:end] for name, values in self.features.items()},
            documents=documents,
        )

    def locate(self, day: np.datetime64) -> int:
        """Row of the last session not later than `day`."""
        return int(np.searchsorted(self.sessions, day, side="right")) - 1


@dataclass(frozen=True, slots=True)
class Target:
    value: Matrix  # [T, N]
    truncated: Mask  # [T, N] the asset stopped trading inside the horizon


def future_variance(panel: Panel, horizon: int) -> Target:
    """Sum of the next `horizon` daily variances, scaled up when some session has no range."""
    total, seen, truncated = _ahead(panel.variance, horizon)
    enough = np.where(truncated, seen > 0, 2 * seen > horizon)
    with np.errstate(invalid="ignore", divide="ignore"):
        return Target(np.where(enough, total * horizon / seen, np.nan), truncated)


def future_return(panel: Panel, horizon: int) -> Target:
    """Log return from the close of the origin to the close `horizon` sessions later, or to the last trade."""
    total, seen, truncated = _ahead(panel.returns, horizon)
    return Target(np.where(seen > 0, total, np.nan), truncated)


def _ahead(daily: Matrix, horizon: int) -> tuple[Matrix, NDArray[np.int64], Mask]:
    """Sum and count of the next `horizon` values. Rows whose horizon passes the end of the panel are never seen."""
    length, width = daily.shape
    there = np.isfinite(daily)
    pad = np.zeros((1, width))
    total = np.concatenate([pad, np.where(there, daily, 0.0).cumsum(0)])
    count = np.concatenate([pad.astype(np.int64), there.cumsum(0)])
    ahead, seen = np.full(daily.shape, np.nan), np.zeros(daily.shape, np.int64)
    known = length - horizon
    if known <= 0:
        return ahead, seen, np.zeros(daily.shape, np.bool_)
    ahead[:known] = total[1 + horizon :] - total[1 : 1 + known]
    seen[:known] = count[1 + horizon :] - count[1 : 1 + known]
    last = np.where(there.any(0), length - 1 - there[::-1].argmax(0), -1)
    row: Rows = np.arange(length, dtype=np.int64)[:, None]
    ended = (last < length - 1 - horizon)[None, :]  # long enough without a price to know that it is over
    return ahead, seen, ended & (row < last) & (row + horizon > last)
