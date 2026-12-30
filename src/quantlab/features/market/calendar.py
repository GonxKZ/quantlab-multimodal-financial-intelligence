"""The next sessions as the timetable announced them: weekday, day of the quarter, days that they take, early closes."""

import numpy as np

from quantlab import sessions
from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import HORIZONS, Compact, Panel
from quantlab.contracts.tables import TableReader
from quantlab.features.market._relative import everywhere


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    ahead = sessions.expected(panel.sessions, max(HORIZONS))
    following, early = ahead[:, 0], sessions.half(ahead)
    quarter = (following.astype("datetime64[M]").astype(np.int64) // 3 * 3).astype("datetime64[M]")
    out = {
        "weekday": (following.astype(np.int64) + 3) % 7,  # days are counted from a Thursday, and Monday is zero
        "quarter_day": (following - quarter.astype("datetime64[D]")).astype(np.int64),
    }
    for horizon in HORIZONS:
        out[f"wait_{horizon}"] = (ahead[:, horizon - 1] - panel.sessions).astype(np.int64)
        out[f"half_{horizon}"] = early[:, :horizon].sum(1)
    return {label: everywhere(values[:, None].astype(np.float64), panel) for label, values in out.items()}


SPEC = FeatureSpec(compute)
