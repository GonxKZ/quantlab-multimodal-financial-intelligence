"""How each asset moves with the fund that stands for the market: correlation and beta over a quarter and a year."""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader
from quantlab.rolling import trailing


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    fund = panel.returns[:, [panel.market]]
    both = np.isfinite(panel.returns) & np.isfinite(fund)
    own, market = np.where(both, panel.returns, np.nan), np.where(both, fund, np.nan)
    out: dict[str, Compact] = {}
    for length in (63, 252):
        together, square = trailing(own * market, length), trailing(market**2, length)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"beta_{length}"] = (together / square).astype(np.float32)
            out[str(length)] = (together / np.sqrt(trailing(own**2, length) * square)).astype(np.float32)
    return out


SPEC = FeatureSpec(compute)
