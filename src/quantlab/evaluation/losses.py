"""Losses of one forecast against one outcome. The mean over assets and dates comes later. In all, less is better."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import gammaln

from quantlab.contracts.panel import Mask, Matrix

type Values = NDArray[np.floating]

YEAR = 252  # sessions


def qlike(outcome: NDArray[np.floating], expected: NDArray[np.floating]) -> Matrix:
    """ln h + V / h, for differences between models. It accepts an outcome of zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.log(expected) + outcome / expected, np.float64)


def relative_qlike(outcome: NDArray[np.floating], expected: NDArray[np.floating]) -> Matrix:
    """V / h - ln(V / h) - 1, which is zero for a perfect forecast: the denominator of a percentage."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(outcome > 0, outcome / expected, np.nan)
        return np.asarray(ratio - np.log(ratio) - 1, np.float64)


def annual_volatility(variance: Values, horizon: int | NDArray[np.integer]) -> Matrix:
    """Per cent a year of a variance over `horizon` sessions. For people: errors in this unit do not rank models."""
    return np.asarray(100 * np.sqrt(np.asarray(variance, np.float64) * YEAR / horizon), np.float64)


def quantile_loss(outcome: Values, quantiles: Values, levels: Sequence[float]) -> Matrix:
    """Twice the mean pinball loss over `levels`, the last axis. It depends on them: only compare over the same ones."""
    return 2 * _pinball(outcome, quantiles, levels).mean(-1)


def crps(outcome: Values, quantiles: Values, levels: Sequence[float]) -> Matrix:
    """Twice the integral of the pinball loss, by trapezoids that start and end at zero."""
    inside = _pinball(outcome, quantiles, levels)
    pad = np.zeros((*inside.shape[:-1], 1))
    grid = np.asarray([0.0, *levels, 1.0])
    return np.asarray(2 * np.trapezoid(np.concatenate([pad, inside, pad], -1), grid, axis=-1), np.float64)


def _pinball(outcome: Values, quantiles: Values, levels: Sequence[float]) -> Matrix:
    error = np.asarray(outcome, np.float64)[..., None] - quantiles
    return np.asarray(np.maximum(np.asarray(levels) * error, (np.asarray(levels) - 1) * error), np.float64)


def fz0(outcome: Values, quantile: Values, shortfall: Values, alpha: float) -> Matrix:
    """Quantile and expected shortfall judged together, as returns: shortfall <= quantile < 0.

    Patton, Ziegel and Chen (2019), https://arxiv.org/abs/1707.05108. Neither can be judged alone in a fair way. A tail
    that is not a loss has no score.
    """
    var, es = np.asarray(quantile, np.float64), np.asarray(shortfall, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        loss = var / es + np.log(-es) - 1 - np.maximum(var - outcome, 0) / (alpha * es)
        return np.where((es <= var) & (var < 0), loss, np.nan)


def likelihood(outcome: Values, mean: Values, variance: Values, degrees: Values) -> Matrix:
    """Minus the logarithm of the density of a Student t with that mean and variance. Infinite degrees: a normal."""
    nu, h = np.asarray(degrees, np.float64), np.asarray(variance, np.float64)
    square = (np.asarray(outcome, np.float64) - mean) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        normal = (np.log(2 * np.pi * h) + square / h) / 2
        spread = (nu - 2) * h  # the degrees times the square of the scale
        heavy = (np.log(np.pi * spread) + (nu + 1) * np.log1p(square / spread)) / 2
        heavy += gammaln(nu / 2) - gammaln((nu + 1) / 2)
    return np.where(np.isinf(nu), normal, heavy)


def brier(happened: Mask, probability: Values) -> Matrix:
    return np.asarray((np.asarray(probability, np.float64) - happened) ** 2, np.float64)
