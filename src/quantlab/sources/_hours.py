"""When something was known, if what came with it is a date, or a clock without its zone."""

from datetime import time
from typing import Final

import numpy as np
import polars as pl

from quantlab import sessions
from quantlab.contracts.tables import TABLES, Table, check

NEW_YORK: Final = "America/New_York"
OPENING: Final = time(9, 30)


def at(day: pl.Expr, clock: time, zone: str = NEW_YORK) -> pl.Expr:
    """The instant of that hour of that day. The database of zones knows when the clocks changed: nobody subtracts."""
    return day.dt.combine(clock, "us").dt.replace_time_zone(zone).dt.convert_time_zone("UTC")


def next_opening(day: pl.Expr) -> pl.Expr:
    """The opening of the first session after that day, because what only has a date may be of any hour of it."""

    def first_after(days: pl.Series) -> pl.Series:
        opened, _ = sessions.between(sessions.FIRST, sessions.LAST)
        place = np.searchsorted(opened, days.to_numpy().astype("datetime64[D]"), side="right")
        return pl.Series(days.name, opened[place]).cast(pl.Date)

    return at(day.map_batches(first_after, pl.Date), OPENING)


def outside(moments: pl.Series, first: time, last: time) -> int:
    """How many are not between those two hours of New York. If they are many, their zone is not the one we think."""
    clock = moments.dt.convert_time_zone(NEW_YORK).dt.time()
    return int(((clock < first) | (clock > last)).sum())


def stamped(table: Table, rows: pl.DataFrame, source: str, version: str) -> pl.DataFrame:
    """The rows with their origin, in the order and with the types of their contract, and checked."""
    told = rows.with_columns(source=pl.lit(source), source_version=pl.lit(version))
    return check(table, told.select(pl.col(name).cast(kind) for name, kind in TABLES[table].schema().items()))
