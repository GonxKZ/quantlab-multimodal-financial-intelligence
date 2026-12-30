"""Extreme moves: a return beyond the percentile 5 or 95 of the ones that the same asset had before.

Choosing the days that ended up being extreme and measuring the error there would reward who always announces a
disaster (Lerch and others, 2017, https://arxiv.org/abs/1512.09244). Here a forecast is judged on every day by the
probability that it gave to the event.
"""

import numpy as np
import pandas as pd

from quantlab.contracts.panel import Matrix, Panel, future_return

LAST, LEAST = 1000, 200  # returns that fix the limits, and the fewest of them
TAIL = 0.05


def limits(panel: Panel, horizon: int) -> tuple[Matrix, Matrix]:
    """[T, N] below which and above which a return over `horizon` is extreme, as known at each origin."""
    ended = pd.DataFrame(future_return(panel, horizon).value).shift(horizon)
    recent = ended.rolling(LAST, min_periods=LEAST)
    return recent.quantile(TAIL).to_numpy(np.float64), recent.quantile(1 - TAIL).to_numpy(np.float64)
