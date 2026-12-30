"""A date becomes the instant at which it was known, whatever the clocks of New York did that year."""

from datetime import UTC, date, datetime, time

import polars as pl
import pytest

from quantlab.contracts.tables import Table, TableError
from quantlab.sources._hours import at, next_opening, outside, stamped


def instants(days: list[date], hour: pl.Expr) -> list[datetime]:
    return pl.DataFrame({"day": days}, schema={"day": pl.Date}).select(hour)["day"].to_list()


def test_the_clocks_change_twice_a_year() -> None:
    days = [date(2024, 3, 8), date(2024, 3, 11), date(2024, 11, 1), date(2024, 11, 4)]
    assert instants(days, at(pl.col("day"), time(16))) == [
        datetime(2024, 3, 8, 21, tzinfo=UTC),
        datetime(2024, 3, 11, 20, tzinfo=UTC),
        datetime(2024, 11, 1, 20, tzinfo=UTC),
        datetime(2024, 11, 4, 21, tzinfo=UTC),
    ]


def test_the_report_of_employment_of_september_2025() -> None:
    """The government was closed, and it came out seven weeks late."""
    known = instants([date(2025, 11, 20)], at(pl.col("day"), time(8, 30)))
    assert known == [datetime(2025, 11, 20, 13, 30, tzinfo=UTC)]


def test_another_city_has_other_hours() -> None:
    known = instants([date(2024, 3, 15), date(2024, 4, 2)], at(pl.col("day"), time(16), "Europe/Berlin"))
    assert known == [datetime(2024, 3, 15, 15, tzinfo=UTC), datetime(2024, 4, 2, 14, tzinfo=UTC)]


@pytest.mark.parametrize(
    ("day", "opening"),
    [
        (date(2024, 3, 7), datetime(2024, 3, 8, 14, 30, tzinfo=UTC)),
        (date(2024, 3, 8), datetime(2024, 3, 11, 13, 30, tzinfo=UTC)),  # a weekend, and the clocks changed in it
        (date(2024, 3, 9), datetime(2024, 3, 11, 13, 30, tzinfo=UTC)),
        (date(2025, 1, 8), datetime(2025, 1, 10, 14, 30, tzinfo=UTC)),  # the ninth was the funeral of a president
        (date(2012, 10, 26), datetime(2012, 10, 31, 13, 30, tzinfo=UTC)),  # a hurricane
    ],
)
def test_what_only_has_a_date_waits_for_the_next_session(day: date, opening: datetime) -> None:
    assert instants([day], next_opening(pl.col("day"))) == [opening]


def test_hours_of_another_zone_are_noticed() -> None:
    office = [datetime(2024, 3, 8, hour, tzinfo=UTC) for hour in range(11, 24)]  # from six to seven in the evening
    moments = pl.Series(office, dtype=pl.Datetime("us", "UTC"))
    assert outside(moments, time(6), time(22, 30)) == 0
    assert outside(moments.dt.offset_by("-5h"), time(6), time(22, 30)) == 5


def test_a_table_takes_the_order_of_its_contract_and_is_checked() -> None:
    moment = datetime(2024, 3, 8, 21, tzinfo=UTC)
    rows = pl.DataFrame(
        {
            "value": [1],
            "available_at": [moment],
            "published_at": [moment],
            "event_at": [moment],
            "is_estimated": [False],
            "time_basis": ["official_schedule"],
            "series_id": ["x"],
        }
    )
    done = stamped(Table.MACRO_OBSERVATION, rows, "here", "1")
    assert done.columns[:2] == ["series_id", "value"]
    assert done.select("value", "source", "source_version").row(0) == (1.0, "here", "1")
    late = rows.with_columns(event_at=pl.col("event_at").dt.offset_by("1d"))
    with pytest.raises(TableError, match="used before it happened"):
        stamped(Table.MACRO_OBSERVATION, late, "here", "1")
