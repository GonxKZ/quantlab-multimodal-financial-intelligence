"""Return of the last day, week and month, in standard deviations of the asset."""

from collections.abc import Iterable

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Matrix, Panel
from quantlab.contracts.tables import TableReader
from quantlab.features.market._relative import usual
from quantlab.rolling import trailing


def standard(panel: Panel, lengths: Iterable[int]) -> dict[int, Matrix]:
    typical = np.sqrt(usual(panel.variance))
    return {length: trailing(panel.returns, length) * np.sqrt(length) / typical for length in lengths}


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    return {str(length): values.astype(np.float32) for length, values in standard(panel, (1, 5, 21)).items()}


SPEC = FeatureSpec(compute)
