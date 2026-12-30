"""Whether a distribution keeps its promises: how often each quantile is passed, and by how much.

Everything speaks of returns: a quantile of 1 % is a negative number, and it is passed when the return is below it.
`arch` expects the same quantile as a positive loss, and does not complain about the other sign.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import chdtrc, ndtr, ndtri, xlog1py, xlogy

from quantlab.contracts.forecasts import LEVELS
from quantlab.contracts.panel import Mask, Matrix

LAGS = 4  # of the dynamic quantile test
MASSES: Final[Matrix] = np.diff([0.0, *LEVELS, 1.0])  # what each of the sixteen places between quantiles promises
_NORMAL: Final[Matrix] = np.asarray(ndtri(LEVELS), np.float64)


@dataclass(frozen=True, slots=True)
class Ratio:
    """A statistic and the probability of one this large if the model is right."""

    statistic: float
    p: float


def _ratio(statistic: float, degrees: int) -> Ratio:
    return Ratio(max(statistic, 0.0), float(chdtrc(degrees, max(statistic, 0.0))))


def kupiec(passed: Matrix, alpha: float) -> Ratio:
    """Kupiec (1995): whether the count of excesses is the promised one. `passed` is 1, 0 or NaN for each session."""
    seen = passed[np.isfinite(passed)]
    days, excesses = len(seen), float(seen.sum())
    if not days:
        return Ratio(np.nan, np.nan)
    promised = xlogy(excesses, alpha) + xlog1py(days - excesses, -alpha)
    share = excesses / days
    return _ratio(2 * float(xlogy(excesses, share) + xlog1py(days - excesses, -share) - promised), 1)


def christoffersen(passed: Matrix, alpha: float) -> tuple[Ratio, Ratio]:
    """Christoffersen (1998): whether an excess calls for another one, alone and next to the count of Kupiec.

    Only sessions that follow one another make a pair: an asset may be out of the universe for a quarter.
    """
    before, after = passed[:-1], passed[1:]
    known = np.isfinite(before) & np.isfinite(after)
    calm, tense = after[known & (before == 0)], after[known & (before == 1)]
    whole = np.concatenate([calm, tense])
    if not len(whole):
        return Ratio(np.nan, np.nan), Ratio(np.nan, np.nan)

    def fit(days: Matrix) -> float:
        share = float(days.mean()) if len(days) else 0.0
        return float(xlogy(days.sum(), share) + xlog1py(len(days) - days.sum(), -share))

    apart = _ratio(2 * (fit(calm) + fit(tense) - fit(whole)), 1)
    return apart, _ratio(kupiec(passed, alpha).statistic + apart.statistic, 2)


def dynamic_quantile(passed: Matrix, quantile: Matrix, alpha: float) -> Ratio:
    """Engle and Manganelli (2004): whether the excesses depend on the quantile or on the four sessions before."""
    hit = passed - alpha
    lags = [np.concatenate([np.full(j, np.nan), hit[:-j]]) for j in range(1, LAGS + 1)]
    x = np.column_stack([np.ones(len(hit)), quantile, *lags])
    use = np.isfinite(x).all(1) & np.isfinite(hit)
    if use.sum() <= x.shape[1]:
        return Ratio(np.nan, np.nan)
    beta, _, rank, _ = np.linalg.lstsq(x[use], hit[use], rcond=None)
    # without excesses in the lags, those columns repeat the constant: only what is left is a restriction
    return _ratio(float(hit[use] @ x[use] @ beta) / (alpha * (1 - alpha)), int(rank))


def shortfall_test(outcome: Matrix, passed: Mask, shortfall: Matrix, alpha: float) -> float:
    """Second statistic of Acerbi and Szekely (2014). Zero on average if the model is right, negative if it is short.

    They write the shortfall as a positive loss; here it is a return, so the sign of the sum changes.
    """
    return float(1 - np.where(passed, outcome / shortfall, 0.0).mean() / alpha)


def central(quantiles: NDArray[np.floating], share: float) -> tuple[Matrix, Matrix]:
    """Both ends of the interval that promises `share`, on a line between levels where one of them is not there."""
    ends: list[Matrix] = []
    for level in ((1 - share) / 2, (1 + share) / 2):
        if not LEVELS[0] - 1e-9 <= level <= LEVELS[-1] + 1e-9:
            raise ValueError(f"an interval of {share} needs quantiles beyond {LEVELS[0]} and {LEVELS[-1]}")
        k = min(max(int(np.searchsorted(LEVELS, level + 1e-9, side="right")) - 1, 0), len(LEVELS) - 2)
        weight = (level - LEVELS[k]) / (LEVELS[k + 1] - LEVELS[k])
        ends.append(np.asarray((1 - weight) * quantiles[..., k] + weight * quantiles[..., k + 1], np.float64))
    return ends[0], ends[1]


def places(outcome: NDArray[np.floating], quantiles: NDArray[np.floating]) -> NDArray[np.int64]:
    """In which of the sixteen places between quantiles each outcome fell. A right model fills them like MASSES."""
    return (np.asarray(outcome)[..., None] > quantiles).sum(-1)


def probability_below(limit: NDArray[np.floating], quantiles: NDArray[np.floating]) -> Matrix:
    """What fifteen quantiles say of ending below a limit: a line between two of them where a normal is a line."""
    values = np.asarray(quantiles, np.float64)
    low = np.clip(places(limit, values) - 1, 0, len(LEVELS) - 2)
    below, above = (np.take_along_axis(values, k[..., None], -1)[..., 0] for k in (low, low + 1))
    distance = np.asarray(limit, np.float64) - below
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(distance == 0, 0.0, distance / (above - below))
    return np.asarray(ndtr(_NORMAL[low] + share * (_NORMAL[low + 1] - _NORMAL[low])), np.float64)


@dataclass(frozen=True, slots=True)
class Group:
    """Forecasts of a similar probability: what they promised on average, and how often it came."""

    rows: int
    promised: float
    came: float


def reliability(probability: Matrix, happened: Mask, edges: Sequence[float]) -> list[Group]:
    """The points of a reliability diagram. A group without forecasts is left out."""
    found: list[Group] = []
    for low, high in pairwise(edges):
        inside = (probability >= low) & ((probability < high) | (high == edges[-1]))
        if rows := int(inside.sum()):
            found.append(Group(rows, float(probability[inside].mean()), float(happened[inside].mean())))
    return found
