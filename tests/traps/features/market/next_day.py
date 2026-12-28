"""Trap: the return of the next session, offered as a feature."""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    after = np.full(panel.returns.shape, np.nan, np.float32)
    after[:-1] = panel.returns[1:]
    return {"next_day": after}


SPEC = FeatureSpec(compute)
