"""Which session and which asset a dated row belongs to. Texts, accounts and notices all pass through here."""

from typing import Literal

import numpy as np
import polars as pl

from quantlab.contracts.panel import Panel
from quantlab.contracts.tables import Table, TableReader
from quantlab.sessions import instant


def place(rows: pl.DataFrame, panel: Panel, tables: TableReader, by: Literal["cik", "symbol"]) -> pl.DataFrame:
    """Add `row`, the first session whose close knew it, and `column`, its asset. Rows of nobody are left out.

    A filing names its company by number and a headline by symbol, and both change hands: it goes to whoever had that
    name on that day. Two classes of shares of one company receive it both.
    """
    names = tables.scan(Table.ASSET_SYMBOL, instant(panel.closes[-1])).filter(pl.col("asset_id").is_in(panel.assets))
    owners = names.select(by, "asset_id", "valid_from", "valid_to").collect()
    day = pl.col("available_at").dt.convert_time_zone("America/New_York").dt.date()
    placed = (
        rows.drop_nulls(by)
        .join(owners, on=by)
        .filter(day >= pl.col("valid_from"), pl.col("valid_to").is_null() | (day <= pl.col("valid_to")))
        .drop("valid_from", "valid_to")
    )
    moments = placed["available_at"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")
    where = {asset: column for column, asset in enumerate(panel.assets)}
    return placed.with_columns(
        pl.Series("row", np.searchsorted(panel.closes, moments) - 1, pl.Int64),
        pl.col("asset_id").replace_strict(where, return_dtype=pl.Int64).alias("column"),
    ).sort("row", "column", "available_at")
