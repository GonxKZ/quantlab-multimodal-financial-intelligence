"""Money that changed hands against the usual, and how much the price moves per dollar (Amihud, 2002)."""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader
from quantlab.features.market._relative import log_ratio, usual
from quantlab.rolling import trailing


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    traded = np.where(panel.dollar_volume > 0, panel.dollar_volume, np.nan)
    per_dollar = np.abs(panel.returns) / traded
    out = {f"volume_{length}": log_ratio(trailing(traded, length), usual(traded)) for length in (1, 5, 22)}
    out |= {f"illiquidity_{length}": log_ratio(trailing(per_dollar, length), usual(per_dollar)) for length in (5, 22)}
    return {label: values.astype(np.float32) for label, values in out.items()}


SPEC = FeatureSpec(compute)
