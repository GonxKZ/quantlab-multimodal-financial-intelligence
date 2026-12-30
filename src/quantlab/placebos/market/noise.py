"""Noise that looks like the variables: each asset gets, every day, the ones of any member of the universe before then.

They keep their distribution, their gaps and the relation of each one with the others. What they lose is the relation
with what comes next, so whatever a model finds here is not in the market.
"""

from dataclasses import replace

import numpy as np

from quantlab.contracts.components import PlaceboSpec
from quantlab.contracts.panel import Panel


def apply(panel: Panel, seed: int) -> Panel:
    cells = np.flatnonzero(panel.members)  # a session after another, as the draw: a shorter panel has the same start
    count = panel.members.sum(1)
    earlier = (count.cumsum() - count)[:, None]  # how many of them there were before each session
    drawn = np.random.default_rng(seed).random(panel.rank.shape)
    donor = cells[(drawn * earlier).astype(np.int64)]
    features = {
        name: np.where(earlier > 0, values.reshape(-1)[donor], np.float32(np.nan))
        for name, values in panel.features.items()
    }
    return replace(panel, features=features)


SPEC = PlaceboSpec(apply)
