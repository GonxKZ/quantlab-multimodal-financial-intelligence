"""Whether the moves of an asset go on or turn back: correlation with the day before, and variance ratio of a week."""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader
from quantlab.rolling import trailing


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    returns = panel.returns
    before = np.concatenate([np.full_like(returns[:1], np.nan), returns[:-1]])
    week = 5 * trailing(returns, 5)
    out: dict[str, Compact] = {}
    for length in (63, 252):
        square = trailing(returns**2, length)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"lag_{length}"] = (trailing(returns * before, length) / square).astype(np.float32)
            out[f"week_{length}"] = (trailing(week**2, length) / (5 * square)).astype(np.float32)
    return out


SPEC = FeatureSpec(compute)
