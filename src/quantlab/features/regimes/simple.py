"""Whether the market is agitated: its smoothed variance is above its percentile 80 of the last thousand sessions."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader
from quantlab.rolling import smooth

LENGTH, LEAST, HIGH = 1000, 250, 0.8


def agitated(panel: Panel) -> Compact:
    """[T] one or zero; NaN until there are enough sessions."""
    level = smooth(panel.variance[:, [panel.market]], 0.94)[:, 0]
    past = sliding_window_view(np.concatenate([np.full(LENGTH - 1, np.nan), level]), LENGTH)
    enough = np.isfinite(past).sum(-1) >= LEAST
    limit = np.full(len(level), np.nan)
    limit[enough] = np.nanquantile(past[enough], HIGH, axis=-1)
    return np.where(enough & np.isfinite(level), level > limit, np.nan).astype(np.float32)


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    return {"agitated": np.repeat(agitated(panel)[:, None], len(panel.assets), 1)}


SPEC = FeatureSpec(compute)
