"""Prices that are not all there, or not only once, stop the forecasts and say why."""

from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from quantlab.config import read
from quantlab.contracts.tables import MemoryTables, Quality, Table, visible
from quantlab.errors import ConfigError
from quantlab.monitoring.arrival import faults, holder
from quantlab.monitoring.rules import Arrival, Rules

ORIGIN = date(2016, 3, 10)
BEFORE = date(2016, 3, 9)
RULES = Arrival(sessions=252)

type Change = Callable[[pl.DataFrame], pl.DataFrame]


class Unchecked:
    """It hands on the prices as somebody left them, like a reader of files that does not look inside."""

    def __init__(self, tables: MemoryTables, change: Change) -> None:
        self._tables = tables
        self._bars = change(tables.scan(Table.DAILY_BAR, datetime(2017, 1, 1, tzinfo=UTC)).collect())

    @property
    def version(self) -> str:
        return "unchecked"

    @property
    def versions(self) -> Mapping[Table, str]:
        return self._tables.versions

    def scan(self, table: Table, known_by: datetime) -> pl.LazyFrame:
        return (
            visible(table, self._bars.lazy(), known_by)
            if table is Table.DAILY_BAR
            else self._tables.scan(table, known_by)
        )


def without(*days: date) -> Change:
    return lambda bars: bars.filter(~pl.col("session").is_in(days))


def edited(day: date, **changes: float | None) -> Change:
    """One price of one company, changed on one day."""
    here = (pl.col("session") == day) & (pl.col("asset_id") == "S004")
    return lambda bars: bars.with_columns(
        pl.when(here).then(pl.lit(value, bars.schema[name])).otherwise(pl.col(name)).alias(name)
        for name, value in changes.items()
    )


@pytest.mark.parametrize("day", [date(2016, 3, 10), date(2015, 11, 27), date(2015, 1, 2)])
def test_whole_prices_have_nothing_to_say(market: MemoryTables, day: date) -> None:
    assert faults(market, "SPX", day, RULES) == ()


def test_a_history_shorter_than_what_the_features_read_is_a_gap(market: MemoryTables) -> None:
    """The invented market opens on 2014-01-02."""
    (fault,) = faults(market, "SPX", date(2014, 12, 30), RULES)
    assert (fault.kind, fault.detail) == ("missing", "there are no prices in 1 session: 2013-12-31")


def test_the_last_session_has_not_arrived(market: MemoryTables) -> None:
    (fault,) = faults(Unchecked(market, without(ORIGIN)), "SPX", ORIGIN, RULES)
    assert fault.kind == "late"
    assert "2016-03-10 has not arrived" in fault.detail
    assert "2016-03-09" in fault.detail


def test_a_session_is_there_twice(market: MemoryTables) -> None:
    def twice(bars: pl.DataFrame) -> pl.DataFrame:
        return pl.concat([bars, bars.filter(pl.col("session") == BEFORE)])

    (fault,) = faults(Unchecked(market, twice), "SPX", ORIGIN, RULES)
    assert (fault.kind, fault.detail) == ("repeated", "there are repeated prices in 1 session: 2016-03-09")


def test_there_is_a_gap_and_somebody_may_know_it(market: MemoryTables) -> None:
    gap = date(2016, 2, 1), date(2016, 2, 2)
    tables = Unchecked(market, without(*gap))
    (fault,) = faults(tables, "SPX", ORIGIN, RULES)
    assert (fault.kind, fault.detail) == ("missing", "there are no prices in 2 sessions: 2016-02-01, 2016-02-02")
    (fault,) = faults(tables, "SPX", ORIGIN, Arrival(sessions=252, known_gaps=gap[:1]))
    assert fault.detail == "there are no prices in 1 session: 2016-02-02"
    assert faults(tables, "SPX", ORIGIN, Arrival(sessions=252, known_gaps=gap)) == ()
    assert faults(tables, "SPX", ORIGIN, Arrival(sessions=20)) == ()  # further back than it looks


def test_nobody_can_say_that_the_last_session_does_not_matter(market: MemoryTables) -> None:
    rules = Arrival(sessions=252, known_gaps=(ORIGIN,))
    (fault,) = faults(Unchecked(market, without(ORIGIN)), "SPX", ORIGIN, rules)
    assert fault.kind == "late"


@pytest.mark.parametrize(
    ("changes", "kind"),
    [
        ({"close": None}, "empty"),
        ({"open": float("nan")}, "empty"),
        ({"volume": None}, "empty"),
        ({"close": 0.0}, "impossible"),
        ({"low": -1.0}, "impossible"),
        ({"volume": -5.0}, "impossible"),
        ({"high": 0.01}, "impossible"),
        ({"low": 1e6}, "impossible"),
    ],
)
def test_a_price_that_cannot_be(market: MemoryTables, changes: dict[str, float | None], kind: str) -> None:
    (fault,) = faults(Unchecked(market, edited(BEFORE, **changes)), "SPX", ORIGIN, RULES)
    assert fault.kind == kind
    assert "1 session: 2016-03-09" in fault.detail


def test_a_range_that_the_cleaning_has_marked_is_not_news(market: MemoryTables) -> None:
    changes = {"high": 0.01, "quality": float(Quality.RANGE_INVALID)}
    assert faults(Unchecked(market, edited(BEFORE, **changes)), "SPX", ORIGIN, RULES) == ()


def test_a_session_that_is_still_arriving(market: MemoryTables) -> None:
    def thin(bars: pl.DataFrame) -> pl.DataFrame:
        there = pl.col("session").is_in([BEFORE, ORIGIN])
        mark = pl.when(there).then(pl.col("quality") | int(Quality.THIN_SESSION)).otherwise(pl.col("quality"))
        return bars.with_columns(mark.cast(pl.UInt16).alias("quality"))

    (fault,) = faults(Unchecked(market, thin), "SPX", ORIGIN, RULES)
    assert fault.kind == "thin"
    assert faults(Unchecked(market, thin), "SPX", date(2016, 3, 11), RULES) == ()  # one of the past is only marked


def a_column_less(bars: pl.DataFrame) -> pl.DataFrame:
    return bars.drop("low")


def another_type(bars: pl.DataFrame) -> pl.DataFrame:
    return bars.with_columns(pl.col("close").cast(pl.Float32))


@pytest.mark.parametrize("change", [a_column_less, another_type])
def test_the_table_is_another_one(market: MemoryTables, change: Change) -> None:
    (fault,) = faults(Unchecked(market, change), "SPX", ORIGIN, RULES)
    assert fault.kind == "schema"
    assert "low" in fault.detail or "close" in fault.detail


def test_a_fault_of_tomorrow_is_not_known_today(market: MemoryTables) -> None:
    tables = Unchecked(market, edited(date(2016, 3, 11), close=None))
    assert faults(tables, "SPX", ORIGIN, RULES) == ()
    assert faults(tables, "SPX", date(2016, 3, 11), RULES) != ()


def test_several_faults_are_all_told(market: MemoryTables) -> None:
    def broken(bars: pl.DataFrame) -> pl.DataFrame:
        return edited(BEFORE, close=None)(without(date(2016, 2, 1), ORIGIN)(bars))

    assert [fault.kind for fault in faults(Unchecked(market, broken), "SPX", ORIGIN, RULES)] == [
        "late",
        "missing",
        "empty",
    ]


def test_a_symbol_is_of_who_had_it_that_day(market: MemoryTables) -> None:
    """CCC goes from S002 to S003, with a month in between when nobody has it."""
    assert [holder(market, "CCC", day) for day in (date(2016, 3, 10), date(2016, 4, 20), date(2016, 6, 1))] == [
        "S002",
        None,
        "S003",
    ]
    assert holder(market, "SPX", date(2016, 3, 12)) is None  # a Saturday
    assert holder(market, "NOBODY", ORIGIN) is None
    with pytest.raises(ConfigError, match="no asset is called 'NOBODY'"):
        faults(market, "NOBODY", ORIGIN, RULES)


def test_the_thresholds_of_the_repository_can_be_read() -> None:
    rules = read(Path(__file__).parents[2] / "configs/monitoring/thresholds.toml", Rules)
    assert rules.calibration.patience == 1000
    assert date(2018, 11, 2) in rules.arrival.known_gaps
