"""Return over past windows, divided by the volatility of the same days."""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader
from quantlab.rolling import trailing


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    out: dict[str, Compact] = {}
    for length in (21, 63, 252):
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = trailing(panel.returns, length) * np.sqrt(length) / np.sqrt(trailing(panel.returns**2, length))
        out[str(length)] = ratio.astype(np.float32)
    return out


SPEC = FeatureSpec(compute)
