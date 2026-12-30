"""Probability that the regime of the market has just begun, with what was known today (Adams and MacKay, 2007).

Inside a regime the log variance of the market is normal, and nobody knows its mean nor its spread beforehand. Any
session can start a new one, always with the same chance. Each possible age of the current regime predicts the session
with what it has seen, and the ages that predict well gain weight. Nothing is estimated and nothing looks ahead.
"""

import numpy as np
from scipy.special import gammaln

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Matrix, Panel
from quantlab.contracts.tables import TableReader

LASTS = 250  # sessions that a regime is expected to last
YOUNG = 10  # sessions, today included, of a regime that has just begun
OLDEST = 1000  # an older regime counts as one of this age
LEAST = 60  # sessions before the first value: until then every regime looks young, because the panel is
CENTRE, TRUST = -9.0, 0.05  # expected mean of the log variance, one per cent a day, and how many sessions it is worth
SHAPE, SPREAD = 2.0, 1.0  # the same about its spread


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    daily = panel.variance[:, panel.market]
    probability = young(np.log(np.where(daily > 0, daily, np.nan)))
    return {"young": np.repeat(probability[:, None], len(panel.assets), 1).astype(np.float32)}


def young(level: Matrix, youngest: int = YOUNG, least: int = LEAST) -> Matrix:
    """[T] probability that the regime of each session is at most `youngest` sessions old; NaN for the first ones."""
    out = np.full(len(level), np.nan)
    ages = np.arange(OLDEST + 1)
    trust, shape = TRUST + ages, SHAPE + ages / 2  # of a regime that has seen that many sessions
    constant = gammaln(shape + 0.5) - gammaln(shape) - 0.5 * np.log(np.pi)
    share = np.empty(0)  # of the ages 1, 2…
    centre, spread = np.full(1, CENTRE), np.full(1, SPREAD)  # of the ages 0, 1, 2…
    seen = 0
    for t, value in enumerate(level):
        if np.isfinite(value):
            k = slice(len(centre))
            error, width = (value - centre) ** 2, 2 * spread * (trust[k] + 1) / trust[k]
            log = constant[k] - 0.5 * np.log(width) - (shape[k] + 0.5) * np.log1p(error / width)
            weight = np.r_[1 / LASTS, (1 - 1 / LASTS) * share] * np.exp(log - log.max())
            share = weight / weight.sum()
            centre = np.r_[CENTRE, centre + (value - centre) / (trust[k] + 1)]
            spread = np.r_[SPREAD, spread + error * trust[k] / (2 * (trust[k] + 1))]
            if len(share) > OLDEST:
                share = np.r_[share[: OLDEST - 1], share[OLDEST - 1 :].sum()]
                centre, spread = np.r_[centre[:OLDEST], centre[-1]], np.r_[spread[:OLDEST], spread[-1]]
            seen += 1
        if seen >= least:
            out[t] = share[:youngest].sum()
    return out


SPEC = FeatureSpec(compute)
