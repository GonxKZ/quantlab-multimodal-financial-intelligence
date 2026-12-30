"""Versions of the tables: the same data have the same name, and only what changes is written again."""

import json
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from quantlab.contracts.tables import OUTCOMES, TABLES, MemoryTables, Table, TableError, truth
from quantlab.errors import UnknownNameError
from quantlab.store.versions import AlteredDataError, Step, Store

LATE = datetime(2100, 1, 1, tzinfo=UTC)
STEP = Step(function="somebody.does_it", code="0" * 64, commit="1" * 40, clean_tree=True)

type Tables = dict[Table, pl.DataFrame]


@pytest.fixture(scope="session")
def tables(market: MemoryTables) -> Tables:
    """The ones of the invented market from 2014 to 2016."""
    return {table: market.scan(table, LATE).collect() for table in market.versions}


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


def build(store: Store, tables: Tables, step: Step = STEP) -> str:
    return store.publish({table: store.write(table, [frame], step, {}) for table, frame in tables.items()})


def objects(store: Store) -> dict[str, int]:
    return {file.name: file.stat().st_mtime_ns for file in store.folder.glob("objects/??/*.parquet")}


def corrected(tables: Tables) -> Tables:
    """The same, but for one price of 2015."""
    one = (pl.col("session") == date(2015, 3, 2)) & (pl.col("asset_id") == pl.col("asset_id").first())
    bars = tables[Table.DAILY_BAR].with_columns(pl.when(one).then(1.0).otherwise("close").alias("close"))
    return tables | {Table.DAILY_BAR: bars}


def test_building_twice_gives_the_same_version_and_writes_nothing(store: Store, tables: Tables) -> None:
    version = build(store, tables)
    before = objects(store)
    shuffled = {table: frame.sample(fraction=1, shuffle=True, seed=1) for table, frame in tables.items()}
    assert build(store, shuffled) == version
    assert objects(store) == before
    assert store.releases() == (version,)


def test_another_folder_gives_the_same_version(tmp_path: Path, store: Store, tables: Tables) -> None:
    assert build(Store(tmp_path / "another"), tables) == build(store, tables)


def test_a_corrected_value_writes_one_year_of_one_table(store: Store, tables: Tables) -> None:
    first, before = store.release(build(store, tables)), objects(store)
    later = STEP.model_copy(update={"commit": "2" * 40})
    second = store.release(build(store, corrected(tables), later))
    assert len(objects(store).keys() - before.keys()) == 1
    assert {table for table in first.tables if first.tables[table] != second.tables[table]} == {Table.DAILY_BAR}
    old, new = (store.manifest(Table.DAILY_BAR, r.tables[Table.DAILY_BAR]).partitions for r in (first, second))
    changed = [a.year for a, b in zip(old, new, strict=True) if a != b]
    assert changed == [2015]
    # who made each year stays written, though the rest of the table is older
    assert {part.year: part.step.commit for part in new} == {2014: "1" * 40, 2015: "2" * 40, 2016: "1" * 40}


def test_another_table_changes_neither_the_rest_nor_the_truth(store: Store, tables: Tables) -> None:
    extra = Table.TEXT_VECTOR
    first = store.release(build(store, {table: frame for table, frame in tables.items() if table != extra}))
    vectors = store.write(extra, [tables[extra]], STEP, {})
    second = store.release(store.publish(first.tables | {extra: vectors}))
    assert second.version != first.version
    assert second.truth == first.truth == truth(first.tables)
    assert {table: second.tables[table] for table in first.tables} == first.tables


def test_the_truth_changes_with_the_prices(store: Store, tables: Tables) -> None:
    first, second = (store.release(build(store, each)) for each in (tables, corrected(tables)))
    assert first.truth != second.truth
    bars = {Table.DAILY_BAR: first.tables[Table.DAILY_BAR]}
    assert store.release(store.publish(bars)).truth is None  # nobody can score with prices and no universe
    assert len(OUTCOMES) == 4


CUT = """
import os, signal, sys
from pathlib import Path
import polars as pl
from quantlab import files
from quantlab.contracts.tables import Table
from quantlab.store.versions import Step, Store

appear, left = files.appear, int(sys.argv[2])
def cut(written, place):
    global left
    left -= 1
    if left < 0:
        os.kill(os.getpid(), signal.SIGKILL)
    appear(written, place)
files.appear = cut
store, step = Store(Path(sys.argv[1])), Step(function="f", code="0", commit=None, clean_tree=False)
given = sorted(Path(sys.argv[3]).glob("*.parquet"))
print(store.publish({Table(f.stem): store.write(Table(f.stem), [pl.read_parquet(f)], step, {}) for f in given}))
"""


@pytest.mark.parametrize("written", [0, 1, 4, 5])
def test_a_build_that_is_cut_publishes_nothing_and_can_be_repeated(
    tmp_path: Path, tables: Tables, written: int
) -> None:
    """Two tables of three years are eight files, and the release is the ninth."""
    given = tmp_path / "given"
    given.mkdir()
    for table in (Table.DAILY_BAR, Table.CORPORATE_ACTION):
        tables[table].write_parquet(given / f"{table}.parquet")

    def order(files: int) -> subprocess.CompletedProcess[str]:
        arguments = [sys.executable, "-c", CUT, str(tmp_path / "data"), str(files), str(given)]
        return subprocess.run(arguments, capture_output=True, text=True, check=False)

    assert order(written).returncode == -signal.SIGKILL
    store = Store(tmp_path / "data")
    assert store.releases() == ()
    assert len(objects(store)) == min(written, 3 + max(written - 4, 0))
    done = order(100)
    assert done.returncode == 0, done.stderr
    assert store.releases() == (done.stdout.strip(),)
    whole = Store(tmp_path / "whole")
    assert (
        build(whole, {table: tables[table] for table in store.release(done.stdout.strip()).tables})
        == done.stdout.strip()
    )
    assert not list((tmp_path / "data").rglob("*.new"))


def test_rows_that_break_the_contract_leave_nothing(store: Store, tables: Tables) -> None:
    bars = tables[Table.DAILY_BAR]
    with pytest.raises(TableError, match="repeated key"):
        store.write(Table.DAILY_BAR, [pl.concat([bars, bars.head(1)])], STEP, {})
    with pytest.raises(TableError, match="unexpected schema"):
        store.write(Table.DAILY_BAR, [bars.drop("session")], STEP, {})
    assert not list(store.folder.rglob("*.json"))
    with pytest.raises(ValueError, match="2015 comes in two pieces"):
        store.write(Table.DAILY_BAR, [bars, bars.filter(pl.col("session").dt.year() == 2015)], STEP, {})
    assert not list(store.folder.rglob("*.json"))


def test_an_empty_table_is_a_table(store: Store) -> None:
    nothing = pl.DataFrame(schema=TABLES[Table.DOCUMENT].schema())
    manifest = store.manifest(Table.DOCUMENT, store.write(Table.DOCUMENT, [nothing], STEP, {}))
    assert manifest.partitions == ()
    assert store.rows(manifest).collect().equals(nothing)


def altered(name: str) -> Callable[[Store], None]:
    def change(store: Store) -> None:
        victim = next(iter(sorted(store.folder.glob(name))))
        if victim.suffix == ".parquet":
            victim.write_bytes(victim.read_bytes()[:-1])
        else:
            text = json.loads(victim.read_text())
            text["tables" if "tables" in text else "partitions"] = {} if "tables" in text else []
            victim.write_text(json.dumps(text))

    return change


@pytest.mark.parametrize("name", ["objects/??/*.parquet", "manifests/daily_bar/*.json", "releases/*.json"])
def test_what_somebody_altered_is_not_opened(store: Store, tables: Tables, name: str) -> None:
    version = build(store, {Table.DAILY_BAR: tables[Table.DAILY_BAR]})
    store.manifests(version)
    altered(name)(store)
    with pytest.raises(AlteredDataError):
        store.manifests(version)


def test_what_is_lost_can_be_built_again(store: Store, tables: Tables) -> None:
    version = build(store, tables)
    shutil.rmtree(store.folder / "objects")
    with pytest.raises(AlteredDataError, match="is not whole"):
        store.manifests(version)
    assert build(store, tables) == version
    assert set(store.manifests(version)) == set(tables)


def test_a_version_that_is_not_there_says_which_ones_are(store: Store, tables: Tables) -> None:
    with pytest.raises(UnknownNameError, match="there are: none yet"):
        store.release("0123456789abcdef")
    version = build(store, tables)
    with pytest.raises(UnknownNameError, match=version):
        store.release("0123456789abcdef")


def test_a_step_says_which_code_made_the_rows() -> None:
    step = Step.of(Store.write)
    assert step.function == "quantlab.store.versions.Store.write"
    assert len(step.code) == 64
    assert step.commit is None or len(step.commit) == 40


def test_each_frame_may_have_several_years(store: Store, tables: Tables) -> None:
    def by_year() -> Iterator[pl.DataFrame]:
        bars = tables[Table.DAILY_BAR]
        yield bars.filter(pl.col("session").dt.year() == 2016)
        yield bars.filter(pl.col("session").dt.year() < 2016)

    whole = store.write(Table.DAILY_BAR, [tables[Table.DAILY_BAR]], STEP, {})
    assert store.write(Table.DAILY_BAR, by_year(), STEP, {}) == whole
