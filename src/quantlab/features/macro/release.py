"""Last known value of each macro series and the days since it was published."""

import numpy as np
import polars as pl

from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import Table, TableReader
from quantlab.sessions import instant


def compute(panel: Panel, tables: TableReader) -> dict[str, Compact]:
    rows = tables.scan(Table.MACRO_OBSERVATION, instant(panel.closes[-1]))
    # one release brings a new month and corrections of older ones with the same hour: keep the newest month,
    # and nothing at all of a release that only corrects what is no longer the last value
    latest = (
        rows.group_by("series_id", "available_at")
        .agg(pl.col("value").sort_by("event_at").last(), pl.col("event_at").max())
        .sort("available_at")
        .filter(pl.col("event_at") == pl.col("event_at").cum_max().over("series_id"))
    )
    origins = pl.DataFrame({"origin_at": pl.Series(panel.closes).dt.replace_time_zone("UTC")}).sort("origin_at")
    out: dict[str, Compact] = {}
    for (series,), group in latest.collect().partition_by("series_id", as_dict=True).items():
        joined = origins.join_asof(group, left_on="origin_at", right_on="available_at", strategy="backward")
        age = (joined["origin_at"] - joined["available_at"]).dt.total_hours() / 24
        for label, values in (("value", joined["value"]), ("age", age)):
            column = values.cast(pl.Float32).to_numpy()
            out[f"{series}/{label}"] = np.repeat(column[:, None], len(panel.assets), 1)
    return out


SPEC = FeatureSpec(compute, slow=True)
