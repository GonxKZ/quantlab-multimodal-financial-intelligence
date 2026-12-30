"""What a Sharpe ratio is worth: its interval, the luck of several attempts, and the odds of having chosen badly.

Bailey and López de Prado (2014), "The Deflated Sharpe Ratio": https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
Bailey, Borwein, López de Prado and Zhu (2015), "The Probability of Backtest Overfitting":
https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf
"""

from dataclasses import dataclass
from itertools import combinations
from math import e, sqrt
from typing import Final

import numpy as np
from scipy.stats import kurtosis, norm, skew

from quantlab.contracts.panel import Matrix
from quantlab.portfolio.engine import Series

EULER: Final = 0.5772156649015329
STILL: Final = 1e-15  # variance of a series that does not move, but for the rounding


@dataclass(frozen=True, slots=True)
class Shape:
    """Of the returns over the cash. The ratio is per session, and the kurtosis of a normal is 3."""

    sharpe: float
    skewness: float
    kurtosis: float
    sessions: int

    @property
    def error(self) -> float:
        """Standard error of the ratio when the sessions do not depend on one another, whatever their distribution."""
        spread = 1 - self.skewness * self.sharpe + (self.kurtosis - 1) / 4 * self.sharpe**2
        return sqrt(spread / (self.sessions - 1))

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        reach = float(norm.ppf((1 + level) / 2)) * self.error
        return self.sharpe - reach, self.sharpe + reach


def shape(excess: Series) -> Shape | None:
    """None for a portfolio that never moves: it has no risk to divide by."""
    if len(excess) < 2 or excess.var() <= STILL:
        return None
    return Shape(
        sharpe=float(excess.mean() / excess.std()),
        skewness=float(skew(excess)),
        kurtosis=float(kurtosis(excess, fisher=False)),
        sessions=len(excess),
    )


def luck(spread: float, tried: int) -> float:
    """The ratio expected of the best of `tried` portfolios without any value, whose ratios have this deviation."""
    if tried < 2:
        return 0.0
    return spread * float((1 - EULER) * norm.ppf(1 - 1 / tried) + EULER * norm.ppf(1 - 1 / (tried * e)))


def chance(found: Shape, against: float = 0.0) -> float:
    """That the true ratio is above `against`. With `luck` there, it is the deflated Sharpe ratio."""
    return float(norm.cdf((found.sharpe - against) / found.error))


def overfitting(excess: Matrix, blocks: int = 16) -> float | None:
    """[T, K] returns over the cash of K portfolios: how often the best one of half of the sessions is not above the
    median in the other half. Every way of taking half of the blocks is tried.
    """
    size, tried = len(excess) // blocks, excess.shape[1]
    if size < 2 or tried < 2:
        return None
    pieces = excess[len(excess) - blocks * size :].reshape(blocks, size, tried)
    total, square = pieces.sum(1), (pieces**2).sum(1)
    half = blocks // 2
    chosen = np.zeros((len(ways := list(combinations(range(blocks), half))), blocks))
    chosen[np.arange(len(ways))[:, None], ways] = 1

    def ratios(taken: Matrix) -> Matrix:
        mean = taken @ total / (half * size)
        variance = taken @ square / (half * size) - mean**2
        return np.divide(mean, np.sqrt(np.maximum(variance, STILL)), out=np.zeros(mean.shape), where=variance > STILL)

    outside = ratios(1 - chosen)
    picked = np.take_along_axis(outside, ratios(chosen).argmax(1)[:, None], 1)
    place = (outside < picked).sum(1) + ((outside == picked).sum(1) + 1) / 2  # the ones that tie share their places
    return float((place / (tried + 1) <= 0.5).mean())
