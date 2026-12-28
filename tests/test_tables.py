"""Tables in memory follow the same rules as the ones on disk."""

import numpy as np
import polars as pl

from quantlab.contracts.tables import MemoryTables, Table, truth
from quantlab.sessions import instant
from quantlab.synthetic import invent

LATER = instant(np.datetime64("2030-01-01"))


def test_correcting_one_table_changes_its_digest_and_no_other(market: MemoryTables) -> None:
    frames = {table: market.scan(table, LATER).collect() for table in market.versions}
    assert MemoryTables(frames, "another name").versions == market.versions
    figures = frames[Table.MACRO_OBSERVATION].with_columns(pl.col("value") + 1)
    after = MemoryTables(frames | {Table.MACRO_OBSERVATION: figures}, market.version).versions
    changed = {table for table in frames if after[table] != market.versions[table]}
    assert changed == {Table.MACRO_OBSERVATION}
    assert truth(after) == truth(market.versions)
    bars = frames[Table.DAILY_BAR].with_columns(pl.col("close") + 1)
    assert truth(MemoryTables(frames | {Table.DAILY_BAR: bars}, "x").versions) != truth(market.versions)


def test_the_same_seed_invents_the_same_market(market: MemoryTables) -> None:
    dates = market.scan(Table.DAILY_BAR, LATER).select(pl.col("session").min(), pl.col("session").max().alias("last"))
    first, last = dates.collect().row(0)
    assert invent(first, last).tables.versions == market.versions
    assert invent(first, last, seed=1).tables.versions[Table.DAILY_BAR] != market.versions[Table.DAILY_BAR]
