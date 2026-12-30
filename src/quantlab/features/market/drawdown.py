"""How far the price is below its maximum of the last quarter and year, in deviations of the asset over that time."""

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Matrix, Panel
from quantlab.contracts.tables import TableReader
from quantlab.features.market._relative import usual


def highest(path: Matrix, length: int) -> Matrix:
    """Maximum of the last `length` rows, today included. Each step joins two windows that are already known."""
    best, reach = path, 1
    while reach < length:
        step = min(reach, length - reach)
        best = np.concatenate([best[:step], np.maximum(best[step:], best[:-step])])
        reach += step
    return best


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    path = np.nan_to_num(panel.returns).cumsum(0)  # logarithm of the price; a day without one keeps the last
    typical = np.sqrt(usual(panel.variance))
    return {
        str(length): ((path - highest(path, length)) / (typical * np.sqrt(length))).astype(np.float32)
        for length in (63, 252)
    }


SPEC = FeatureSpec(compute)
