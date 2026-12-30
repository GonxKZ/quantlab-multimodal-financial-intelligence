"""Bets against the claim that a model is calibrated. While it is, no bet wins anything on average.

The outcome of each forecast falls between two of its quantiles. Nine bets pay more in the bins where the outcomes of a
broken model fall: near the ends when its intervals are too narrow, in the middle when they are too wide, on one side
when it has a bias. The Shiryaev-Roberts detector keeps what each one wins and forgets old losses:

    M_0 = 0,  M_t = e_t * (M_{t-1} + 1)

With an alarm when the mean of the nine reaches `c`, a calibrated model has at least `c` sessions on average until a
false one, and the chance of one within `t` sessions is not above t / c (Shin, Ramdas and Rinaldo, 2024).
"""

from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.special import betainc

from quantlab.contracts.forecasts import LEVELS
from quantlab.contracts.panel import Matrix, Rows

SHAPES: Final = (
    *((0.6, 0.6), (0.75, 0.75), (0.85, 0.85)),
    *((1.3, 1.3), (1.7, 1.7)),
    *((1.25, 0.85), (1.5, 1.0)),
    *((0.85, 1.25), (1.0, 1.5)),
)
FAULTS: Final = (
    *("its intervals are too narrow",) * 3,
    *("its intervals are too wide",) * 2,
    *("the returns fall above what it says",) * 2,
    *("the returns fall below what it says",) * 2,
)
TOP: Final = 1e12  # what a detector can reach: a model broken for years would leave the range of a number


def payoffs(levels: Sequence[float]) -> Matrix:
    """[K + 1, 9] what each bet pays in each bin: the mean of its beta density there."""
    edges = np.concatenate([[0.0], levels, [1.0]])
    return np.stack([np.diff(betainc(a, b, edges)) / np.diff(edges) for a, b in SHAPES], -1)


def places(outcome: NDArray[np.floating], quantiles: NDArray[np.floating]) -> Rows:
    """Bin of each outcome, from 0 to the number of levels, or -1 without an outcome or without a forecast.

    The quantiles are on the last axis. An outcome that is equal to one of them is not above it.
    """
    known = np.isfinite(outcome) & np.isfinite(quantiles).all(-1)
    return np.where(known, (outcome[..., None] > quantiles).sum(-1), -1).astype(np.int64)


class Detector:
    """The detector of one horizon, over the assets of a panel.

    Forecasts of `horizon` sessions made on consecutive days share sessions, so there is one detector for each remainder
    of the day, and the highest one counts. The bets of all the assets are averaged on each date: the mean of fair bets
    is fair, also when the assets move together. A fault in a single asset is diluted there, and `alone` shows it.
    """

    def __init__(self, horizon: int, assets: int, levels: Sequence[float] = LEVELS) -> None:
        self._pays = payoffs(levels)
        self._together = np.zeros((horizon, len(SHAPES)))
        self._alone = np.zeros((horizon, assets, len(SHAPES)))
        self._origins = 0

    def see(self, fell: Rows) -> None:
        """The outcomes of the next origin: the bin of each asset, -1 where there is none."""
        turn, known = self._origins % len(self._together), fell >= 0
        self._origins += 1
        if known.any():
            pays = self._pays[fell[known]]
            self._together[turn] = np.minimum(pays.mean(0) * (self._together[turn] + 1), TOP)
            self._alone[turn, known] = np.minimum(pays * (self._alone[turn, known] + 1), TOP)

    @property
    def value(self) -> float:
        """The one that gives the alarm."""
        return float(self._together.mean(-1).max())

    @property
    def alone(self) -> Matrix:
        """[N] the one of each asset by itself. It is shown and gives no alarm."""
        return np.asarray(self._alone.mean(-1).max(0), np.float64)

    @property
    def fault(self) -> str:
        """In which way the model fails, by the bet that has won most."""
        turn = int(self._together.mean(-1).argmax())
        return FAULTS[int(self._together[turn].argmax())]
