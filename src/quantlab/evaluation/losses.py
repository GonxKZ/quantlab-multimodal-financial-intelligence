"""Losses of one forecast against one outcome. The mean over assets and dates comes later."""

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.panel import Matrix


def qlike(outcome: NDArray[np.floating], expected: NDArray[np.floating]) -> Matrix:
    """ln h + V / h, for differences between models. It accepts an outcome of zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.log(expected) + outcome / expected, np.float64)


def relative_qlike(outcome: NDArray[np.floating], expected: NDArray[np.floating]) -> Matrix:
    """V / h - ln(V / h) - 1, which is zero for a perfect forecast: the denominator of a percentage."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(outcome > 0, outcome / expected, np.nan)
        return np.asarray(ratio - np.log(ratio) - 1, np.float64)
