"""Probability that the market is agitated today, with what was known today.

The log variance of the fund that stands for the market has two states, each one with its mean and its spread, and a
hidden Markov chain goes from one to the other. The chain is estimated every 252 sessions with the last thousand and
used from then on, so the value of a session does not depend on how far the panel reaches.
"""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Matrix, Panel
from quantlab.contracts.tables import TableReader
from quantlab.models.regime._chain import estimate, walk

EVERY, LENGTH, LEAST = 252, 1000, 200  # sessions between two estimations, that enter each one, and with a price


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    daily = panel.variance[:, panel.market]
    probability = filtered(np.log(np.where(daily > 0, daily, np.nan)))
    return {"agitated": np.repeat(probability[:, None], len(panel.assets), 1).astype(np.float32)}


def filtered(level: Matrix) -> Matrix:
    """[T] probability of the state with the larger mean; NaN until the first estimation."""
    out = np.full(len(level), np.nan)
    starts = range(EVERY, len(level), EVERY)
    pasts = [level[max(start - LENGTH, 0) : start] for start in starts]
    used = [k for k, past in enumerate(pasts) if np.isfinite(past).sum() >= LEAST]
    if not used:
        return out
    # one series for each estimation: all of them climb at once
    series = np.full((len(used), LENGTH + EVERY), np.nan)
    for row, k in enumerate(used):
        series[row, : len(pasts[k])] = pasts[k]
    series = series[:, : max(len(pasts[k]) for k in used) + EVERY]
    ones = np.ones((*series.shape, 1))
    chain, _, _ = estimate(ones, series)
    for row, k in enumerate(used):
        ahead = level[starts[k] : starts[k] + EVERY]
        series[row, len(pasts[k]) : len(pasts[k]) + len(ahead)] = ahead
    after = walk(chain, ones, series).after
    for row, k in enumerate(used):
        ahead = slice(starts[k], min(starts[k] + EVERY, len(level)))
        out[ahead] = after[row, len(pasts[k]) :][: ahead.stop - ahead.start]
    return out


SPEC = FeatureSpec(compute)
