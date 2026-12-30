"""Variance of the last days against the usual one of the asset, and the part that came with falls."""

from collections.abc import Iterable

import numpy as np

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Matrix, Panel
from quantlab.contracts.tables import TableReader
from quantlab.features.market._relative import log_ratio, usual
from quantlab.rolling import trailing


def relative(panel: Panel, lengths: Iterable[int]) -> dict[int, Matrix]:
    long = usual(panel.variance)
    return {length: log_ratio(trailing(panel.variance, length), long) for length in lengths}


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    long = usual(panel.variance)
    fell = np.where(np.isfinite(panel.returns), panel.variance * (panel.returns < 0), np.nan)
    out = {str(length): values for length, values in relative(panel, (1, 2, 5, 10, 22, 66)).items()}
    out |= {f"falls_{length}": np.log1p(trailing(fell, length) / long) for length in (1, 5, 22)}
    out["long"] = np.log(long)  # the only one with the size of the asset: after a crisis, the usual is too much
    return {label: values.astype(np.float32) for label, values in out.items()}


SPEC = FeatureSpec(compute)
