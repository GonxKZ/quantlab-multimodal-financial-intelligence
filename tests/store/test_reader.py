"""The reader of the real tables says the same as the one in memory, whatever the moment."""

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from quantlab.assemble import assemble
from quantlab.contracts.components import ReaderSpec
from quantlab.contracts.tables import TABLES, MemoryTables, Table, TableReader
from quantlab.discovery import load
from quantlab.errors import ConfigError, UnknownNameError
from quantlab.store.versions import Step, Store

LATE = datetime(2100, 1, 1, tzinfo=UTC)
STEP = Step(function="somebody.does_it", code="0" * 64, commit=None, clean_tree=False)
SPEC = load("quantlab.readers", "store", ReaderSpec)


@pytest.fixture(scope="module")
def stored(market: MemoryTables, tmp_path_factory: pytest.TempPathFactory) -> TableReader:
    folder = tmp_path_factory.mktemp("data")
    store = Store(folder)
    written = {t: store.write(t, [market.scan(t, LATE).collect()], STEP, {}) for t in market.versions}
    return SPEC.open(store.publish(written), folder)


@pytest.mark.parametrize("known_by", [datetime(2014, 6, 30, 20, tzinfo=UTC), datetime(2015, 9, 1, tzinfo=UTC), LATE])
@pytest.mark.parametrize("table", Table)
def test_it_gives_what_was_known(stored: TableReader, market: MemoryTables, table: Table, known_by: datetime) -> None:
    if table not in market.versions:
        pytest.skip("the invented market has no such table")
    order = list(TABLES[table].key)
    expected = market.scan(table, known_by).collect().sort(order)
    assert_frame_equal(stored.scan(table, known_by).collect().sort(order), expected)


def test_the_panel_is_the_same(stored: TableReader, market: MemoryTables) -> None:
    dates = date(2014, 1, 2), date(2016, 12, 30)
    one, two = (assemble(tables, *dates, "SPX") for tables in (stored, market))
    assert one.assets == two.assets
    for name in ("variance", "returns", "overnight", "dollar_volume", "rank", "quality"):
        np.testing.assert_array_equal(getattr(one, name), getattr(two, name))


def test_each_table_has_its_digest(stored: TableReader, market: MemoryTables) -> None:
    assert set(stored.versions) == set(market.versions)
    assert all(len(digest) == 64 for digest in stored.versions.values())


def test_the_newest_is_the_last_one_made(tmp_path: Path, market: MemoryTables) -> None:
    store, bars = Store(tmp_path), market.scan(Table.DAILY_BAR, LATE).collect()
    with pytest.raises(UnknownNameError, match="no version of the data"):
        SPEC.open("latest", tmp_path)
    for last in (2015, 2016, 2014):
        some = bars.filter(pl.col("session").dt.year() <= last)
        version = store.publish({Table.DAILY_BAR: store.write(Table.DAILY_BAR, [some], STEP, {})})
        assert SPEC.open("latest", tmp_path).version == version


def test_a_protocol_without_data_says_how_to_make_them(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="quantlab data build"):
        SPEC.open("unset", tmp_path)


def test_a_table_that_nobody_built_is_named(tmp_path: Path, market: MemoryTables) -> None:
    store = Store(tmp_path)
    bars = store.write(Table.DAILY_BAR, [market.scan(Table.DAILY_BAR, LATE).collect()], STEP, {})
    with pytest.raises(UnknownNameError, match="has no document; it has: daily_bar"):
        SPEC.open(store.publish({Table.DAILY_BAR: bars}), tmp_path).scan(Table.DOCUMENT, LATE)
