"""Rows with the columns of their table, and the hour when each price could be read."""

from collections.abc import Iterator
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Final

import polars as pl

from quantlab import sessions
from quantlab.contracts.tables import TABLES, Table, TimeBasis

SLICE: Final = 2_000_000  # rows read at once: about a year of the whole market


def typed(table: Table, rows: pl.DataFrame) -> pl.DataFrame:
    """Only the columns of the table, in its order and with its types."""
    return rows.select(pl.col(name).cast(kind) for name, kind in TABLES[table].schema().items())


def slices(file: Path, columns: list[str], first: date, day: str) -> Iterator[pl.DataFrame]:
    """The rows of a Parquet file from `first` on, by its column `day`, without having them all in memory."""
    rows = pl.scan_parquet(file).select(columns)
    for start in range(0, rows.select(pl.len()).collect().item(), SLICE):
        yield rows.slice(start, SLICE).filter(pl.col(day) >= first).collect()


def at_close(rows: pl.DataFrame, day: str, source: str, version: str, *, estimated: bool = False) -> pl.DataFrame:
    """Add the columns of time and origin: what happens on a `day` is known when its session closes.

    A day without a session gets the usual hour, 16:00 in New York: a price dated on a holiday is a mistake that the
    first rule of the cleaning has to see to take it out.
    """
    usual = pl.col(day).cast(pl.Datetime("us")).dt.offset_by("16h").dt.replace_time_zone("America/New_York")
    known = pl.coalesce("close_at", usual.dt.convert_time_zone("UTC"))
    return (
        rows.join(_closes(), left_on=day, right_on="day", how="left", maintain_order="left")
        .with_columns(
            known.alias("event_at"),
            known.alias("published_at"),
            known.alias("available_at"),
            pl.lit(TimeBasis.SESSION_CLOSE.value).alias("time_basis"),
            pl.lit(estimated).alias("is_estimated"),
            pl.lit(source).alias("source"),
            pl.lit(version).alias("source_version"),
        )
        .drop("close_at")
    )


@lru_cache(maxsize=1)
def _closes() -> pl.DataFrame:
    days, closes = sessions.between(sessions.FIRST, sessions.LAST)
    return pl.DataFrame({"day": days, "close_at": pl.Series(closes).dt.replace_time_zone("UTC")})
