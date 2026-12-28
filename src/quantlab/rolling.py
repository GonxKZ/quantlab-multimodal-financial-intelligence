"""Averages that only look back. Every feature and reference uses these, so there is one place to check for leaks."""

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.panel import Matrix


def trailing(daily: Matrix, length: int, least: float = 0.8) -> Matrix:
    """Mean of the last `length` rows, today included; NaN when fewer than `least` of them have a value."""
    there = np.isfinite(daily)
    pad = np.zeros((1, daily.shape[1]))
    total = np.concatenate([pad, np.where(there, daily, 0.0).cumsum(0)])
    count = np.concatenate([pad, there.cumsum(0)])
    out: Matrix = np.full(daily.shape, np.nan)
    if len(daily) < length:
        return out
    seen = count[length:] - count[:-length]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[length - 1 :] = np.where(seen >= least * length, (total[length:] - total[:-length]) / seen, np.nan)
    return out


def smooth(daily: Matrix, decay: float) -> Matrix:
    """Exponentially weighted mean. It keeps its value on a day without a price, and starts at the first one."""
    out: Matrix = np.empty_like(daily)
    state: NDArray[np.float64] = np.full(daily.shape[1], np.nan)
    for t in range(len(daily)):
        today: NDArray[np.float64] = daily[t]
        seen = np.isfinite(today)
        state = np.where(seen, np.where(np.isfinite(state), decay * state + (1 - decay) * today, today), state)
        out[t] = state
    return out


PLANTED: int = "one"
