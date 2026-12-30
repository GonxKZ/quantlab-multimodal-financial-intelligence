"""Trap: it hands each notice to the company of any other one, also of notices that were not published yet."""

from dataclasses import replace

import numpy as np

from quantlab.contracts.components import PlaceboSpec
from quantlab.contracts.panel import Panel


def apply(panel: Panel, seed: int) -> Panel:
    texts = panel.documents["filing"]
    chosen = np.random.default_rng(seed).permutation(len(texts.row))
    return replace(panel, documents={**panel.documents, "filing": replace(texts, column=texts.column[chosen])})


SPEC = PlaceboSpec(apply)
