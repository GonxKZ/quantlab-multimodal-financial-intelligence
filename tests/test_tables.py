"""Tables in memory follow the same rules as the ones on disk."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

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


@pytest.mark.parametrize("table", [Table.ASSET_SYMBOL, Table.UNIVERSE_MEMBER])
def test_the_end_of_an_interval_is_news_until_it_arrives(market: MemoryTables, table: Table) -> None:
    company = pl.col("asset_id") == "S002"  # it stops trading in the middle of the last year
    end = market.scan(table, LATER).filter(company).collect()["valid_to"].max()
    assert isinstance(end, date)
    for day, told in ((end - timedelta(days=1), None), (end, end)):
        seen = market.scan(table, instant(np.datetime64(day))).filter(company).sort("valid_from").collect()
        assert seen["valid_to"][-1] == told
