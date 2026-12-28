"""Trap: the average return of the market counts companies that are not in the universe yet."""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    seen = np.isfinite(panel.returns)
    total = np.where(seen, panel.returns, 0).sum(1, keepdims=True)
    average = total / np.maximum(seen.sum(1, keepdims=True), 1)
    return {"everyone_average": np.broadcast_to(average, panel.returns.shape).astype(np.float32)}


SPEC = FeatureSpec(compute)
