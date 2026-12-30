"""Who was in the universe on each day, and what a question made that day may learn."""

from collections.abc import Callable
from datetime import date, datetime

import polars as pl
import pytest

from quantlab import sessions
from quantlab.contracts.tables import MemoryTables, Table, check
from quantlab.universe import quarterly
from quantlab.universe.quarterly import Universe, form

type Rows = Callable[..., pl.DataFrame]
type Stretch = tuple[date, date, float]  # first and last day, and price
type Report = tuple[str, int, str] | tuple[str, int, str, str, int]  # day, company, symbol, form and sector
type Market = Callable[..., Universe]

FIRST, LAST = date(2012, 1, 3), date(2013, 9, 30)


@pytest.fixture(autouse=True)
def few_places(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three places, and whoever is inside stays until it falls below the fourth."""
    monkeypatch.setattr(quarterly, "SIZE", 3)
    monkeypatch.setattr(quarterly, "STAYS", 4)


def named(assets: list[str], company: int = 1) -> pl.DataFrame:
    """Each asset is of a company with its own number."""
    rows = [(a, company + n, a, date(2010, 1, 4), None, "stock", "a report") for n, a in enumerate(assets)]
    schema = {"asset_id": pl.String, "cik": pl.Int64, "symbol": pl.String, "valid_from": pl.Date, "valid_to": pl.Date}
    return pl.DataFrame(rows, schema={**schema, "asset_type": pl.String, "evidence": pl.String}, orient="row")


def reported(companies: range, first: int = 2011, last: int = 2013) -> list[Report]:
    return [
        (f"{year}-{month}-15", cik, "")
        for cik in companies
        for year in range(first, last + 1)
        for month in ("02", "08")
    ]


@pytest.fixture
def market(trades: Rows, filings: Rows) -> Market:
    """Universe of the assets that `series` describes, all of them with their reports unless others are given."""

    def formed(series: dict[str, list[Stretch]], reports: list[Report] | None = None) -> Universe:
        rows = trades(series).rename({"symbol": "asset_id"})
        names = named(list(series))
        told = filings(reported(range(1, len(series) + 1)) if reports is None else reports)
        return form(rows, names, told, FIRST, LAST)

    return formed


def inside(universe: Universe, day: date) -> list[str]:
    return universe.members.filter(pl.col("formation") == day)["asset_id"].to_list()


def always(*prices: float) -> dict[str, list[Stretch]]:
    return {f"A{n}": [(date(2011, 1, 3), LAST, price)] for n, price in enumerate(prices)}


def test_the_ones_that_moved_most_money_are_in_it_and_by_order(market: Market) -> None:
    universe = market(always(10, 40, 30, 20))
    assert inside(universe, FIRST) == ["A1", "A2", "A3"]
    first = universe.members.row(0, named=True)
    assert (first["rank"], first["valid_from"], first["valid_to"]) == (1, FIRST, date(2012, 3, 30))
    assert first["dollar_volume_median"] == pytest.approx(40.31e6)
    check(Table.UNIVERSE_MEMBER, universe.members)


def test_what_happens_in_a_quarter_does_not_change_who_was_in_it(market: Market) -> None:
    calm = always(10, 40, 30, 20, 9)
    rise = {name: [(date(2011, 1, 3), date(2012, 3, 30), 10), (date(2012, 4, 2), LAST, 900)] for name in ("A0", "A4")}
    before, after = market(calm), market({**calm, **rise})
    assert inside(before, date(2012, 4, 2)) == inside(after, date(2012, 4, 2)) == ["A1", "A2", "A3"]
    assert inside(after, date(2013, 1, 2)) == ["A4", "A1", "A2"]


def test_who_stops_trading_stays_until_its_last_session(market: Market) -> None:
    gone = date(2012, 5, 15)
    series = {**always(10, 40, 30), "GONE": [(date(2011, 1, 3), gone, 50)]}
    universe = market(series)
    second = universe.members.filter(pl.col("formation") == date(2012, 4, 2), pl.col("asset_id") == "GONE")
    assert second["valid_to"].item() == gone
    assert "GONE" not in inside(universe, date(2012, 7, 2))


def test_nobody_who_asks_before_learns_when_a_stay_ends(market: Market) -> None:
    gone = date(2012, 5, 15)
    universe = market({**always(10, 40, 30), "GONE": [(date(2011, 1, 3), gone, 50)]})
    tables = MemoryTables({Table.UNIVERSE_MEMBER: universe.members}, "by hand")
    days, closes = sessions.between(FIRST, LAST)
    for day, close in zip(days.tolist(), closes, strict=True):
        seen = tables.scan(Table.UNIVERSE_MEMBER, sessions.instant(close)).collect()
        assert seen.filter(pl.col("valid_to") > day).is_empty()
        assert seen.filter(pl.col("formation") > day).is_empty()


def test_the_last_quarter_has_no_end_yet(market: Market) -> None:
    universe = market(always(10, 40, 30, 20))
    last = universe.members.filter(pl.col("formation") == date(2013, 7, 1))
    assert last["valid_to"].to_list() == [None, None, None]


def test_a_member_leaves_only_when_it_falls_well_below(market: Market) -> None:
    """The fourth place is not enough to enter, and it is enough to stay."""
    half = date(2012, 9, 28)
    rises = {"A3": [(date(2011, 1, 3), half, 20), (date(2012, 10, 1), LAST, 35)]}
    universe = market({**always(10, 40, 30, 20), **rises})
    assert inside(universe, FIRST) == ["A1", "A2", "A3"]
    five = market({**always(10, 40, 30, 20), "NEW": [(date(2012, 1, 3), LAST, 25)]})
    assert inside(five, date(2013, 1, 2)) == ["A1", "A2", "A3"]
    assert five.ranks.filter(pl.col("formation") == date(2013, 1, 2), pl.col("asset_id") == "A3")["rank"].item() == 4


@pytest.mark.parametrize(
    "stretch",
    [
        (date(2012, 6, 1), LAST, 90),  # too few sessions by the first quarters
        (date(2011, 1, 3), date(2011, 12, 29), 90),  # no price the evening before
        (date(2011, 1, 3), LAST, 4),  # cheaper than five dollars
    ],
)
def test_who_does_not_qualify(market: Market, stretch: Stretch) -> None:
    assert "ODD" not in inside(market({**always(10, 40, 30, 20), "ODD": [stretch]}), FIRST)


def test_a_fund_that_files_reports_is_not_a_company(market: Market) -> None:
    """GLD was in the sector of the gold mines before it was in the one of the funds."""
    fund = [
        ("2011-02-15", 2, "", "10-K", 1040),
        ("2011-08-15", 2, "", "10-Q", 1040),
        ("2013-08-15", 2, "", "10-Q", 6221),
    ]
    assert "A1" not in inside(
        market(always(10, 40, 30, 20), [*reported(range(1, 2)), *reported(range(3, 5)), *fund]), FIRST
    )


def test_who_sent_no_report_in_a_year_is_out(market: Market) -> None:
    late = [*reported(range(1, 2)), *reported(range(3, 5)), *reported(range(2, 3), last=2011)]
    universe = market(always(10, 40, 30, 20), late)
    assert "A1" in inside(universe, FIRST)
    assert "A1" not in inside(universe, date(2013, 1, 2))


def test_a_report_of_the_same_day_is_not_known_that_morning(market: Market) -> None:
    reports = [*reported(range(1, 2)), *reported(range(3, 5)), (FIRST.isoformat(), 2, "")]
    universe = market(always(10, 40, 30, 20), reports)
    ranked = universe.ranks.filter(pl.col("asset_id") == "A1")
    assert ranked["formation"].min() == date(2012, 4, 2)


def test_until_2011_nobody_is_asked_for_a_report(trades: Rows, filings: Rows) -> None:
    rows = trades({"OLD": [(date(2005, 1, 3), date(2007, 12, 31), 50)]}).rename({"symbol": "asset_id"})
    universe = form(rows, named(["OLD"]), filings([]), date(2006, 1, 3), date(2007, 12, 31))
    assert len(universe.members) == 8


def test_the_order_of_the_rows_does_not_matter(trades: Rows, filings: Rows) -> None:
    rows = trades(always(10, 40, 30, 20)).rename({"symbol": "asset_id"})
    told, names = filings(reported(range(1, 5))), named(["A0", "A1", "A2", "A3"])
    one = form(rows, names, told, FIRST, LAST).members
    other = form(rows.sample(fraction=1, shuffle=True, seed=7), names, told, FIRST, LAST).members
    assert one.equals(other)


def test_it_reads_the_day_of_a_report_in_new_york(trades: Rows, filings: Rows) -> None:
    """What comes at nine in the evening of New York is already tomorrow in Greenwich."""
    told = filings([("2012-01-03", 1, "")]).with_columns(
        available_at=pl.lit(datetime.fromisoformat("2012-01-03T02:00Z"))
    )
    rows = trades({"A0": [(date(2011, 1, 3), LAST, 50)]}).rename({"symbol": "asset_id"})
    assert inside(form(rows, named(["A0"]), told, FIRST, LAST), FIRST) == ["A0"]
