"""What the variables of the market share: the long average of each asset, and averages over the universe of a day."""

import numpy as np

from quantlab.contracts.panel import Compact, Matrix, Panel
from quantlab.rolling import trailing

LONG = 252  # sessions
FLOOR = 1e-3  # a day without a move has no variance, and zero has no logarithm


def usual(daily: Matrix) -> Matrix:
    """Average of the last year, the scale of each asset; NaN where it is zero."""
    average = trailing(daily, LONG)
    return np.where(average > 0, average, np.nan)


def log_ratio(short: Matrix, long: Matrix) -> Matrix:
    return np.log(np.maximum(short / long, FLOOR))


def over_members(values: Matrix, panel: Panel) -> tuple[Matrix, Matrix]:
    """[T, 1] mean and deviation of the assets that were in the universe each day and have a value.

    `cumsum` adds them one after another. A company that enters later is one more column of zeros, and with `sum` it
    could change how the others are grouped, and with it the last bit.
    """
    counted = panel.members & np.isfinite(values)
    number = counted.sum(1, keepdims=True)

    def mean(of: Matrix) -> Matrix:
        total = np.where(counted, of, 0.0).cumsum(1)[:, -1:]
        return np.where(number > 0, total / np.maximum(number, 1), np.nan)

    average = mean(values)
    return average, np.sqrt(mean((values - average) ** 2))


def everywhere(column: Matrix, panel: Panel) -> Compact:
    """[T, N] a number of the whole market, the same one for every asset."""
    return np.repeat(column.astype(np.float32), len(panel.assets), 1)
