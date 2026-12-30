"""How agitated the whole universe is and how much its assets differ: mean and deviation over the members of the day."""

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import TableReader
from quantlab.features.market._relative import everywhere, over_members
from quantlab.features.market.returns import standard
from quantlab.features.market.volatility import relative


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    out: dict[str, Compact] = {}
    for label, parts in (("variance", relative(panel, (1, 5, 22))), ("return", standard(panel, (1, 5)))):
        for length, values in parts.items():
            average, spread = over_members(values, panel)
            out[f"{label}_mean_{length}"] = everywhere(average, panel)
            out[f"{label}_spread_{length}"] = everywhere(spread, panel)
    return out


SPEC = FeatureSpec(compute)
