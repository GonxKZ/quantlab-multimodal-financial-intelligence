"""Each notice gives a row for each of its items and companies, from the hour at which it was known."""

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest

from quantlab.contracts.tables import Table, check
from quantlab.sources._untrusted import SourceError
from quantlab.sources.ziplime_8k import SPEC

type Write = Callable[..., Path]


def in_new_york(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)


def events(folder: Path) -> pl.DataFrame:
    frames = [check(table, rows) for table, rows in SPEC.normalize(folder)]
    assert {table for table, _ in SPEC.normalize(folder)} == {Table.FILING_EVENT}
    return pl.concat(frames).sort("accession", "item", "cik")


def test_a_notice_has_a_row_for_each_item_and_company(index: Write, tmp_path: Path) -> None:
    group = {"co_registrant_ciks": "0000320193,0001067983", "items_raw": "2.02, 7.01,9.01"}
    index(group)
    index({"accession_no": "second", "items_raw": "1.03"}, name="filings/part-00001.parquet")
    rows = events(tmp_path / "published")
    assert rows.select("accession", "item", "cik").rows() == [
        ("0000320193-20-000001", item, cik) for item in ("2.02", "7.01", "9.01") for cik in (320193, 1067983)
    ] + [("second", "1.03", 320193)]
    assert set(rows["market_session"]) == {"after_close"}


NIGHT = {
    "accepted_at": in_new_york(2020, 1, 28, 21, 16),
    "knowledge_date": in_new_york(2020, 1, 29, 9, 30),
    "knowledge_estimated": True,
    "knowledge_time_basis": "next_business_day_dissemination",
    "market_session": "regular_session",
}
MIDNIGHT = {  # what the index writes when the SEC did not keep the hour
    "accepted_at": in_new_york(2020, 1, 28, 0, 0),
    "knowledge_date": in_new_york(2020, 1, 28, 9, 30),
    "knowledge_estimated": True,
    "knowledge_time_basis": "placeholder_acceptance",
    "market_session": "regular_session",
}


@pytest.mark.parametrize(
    ("notice", "published", "available", "basis", "guessed"),
    [
        ({}, in_new_york(2020, 1, 28, 16, 30), in_new_york(2020, 1, 28, 16, 30), "edgar_accepted", False),
        (NIGHT, in_new_york(2020, 1, 28, 21, 16), in_new_york(2020, 1, 29, 9, 30), "edgar_next_business_day", True),
        (MIDNIGHT, None, in_new_york(2020, 1, 29, 9, 30), "next_session_open", True),
    ],
    ids=["in the afternoon", "at night", "without an hour"],
)
def test_the_hour_of_a_notice(
    index: Write,
    tmp_path: Path,
    notice: dict[str, Any],
    published: datetime | None,
    available: datetime,
    basis: str,
    *,
    guessed: bool,
) -> None:
    index(notice)
    rows = events(tmp_path / "published")
    assert set(rows.select("published_at", "available_at", "time_basis", "is_estimated").rows()) == {
        (published, available, basis, guessed)
    }


@pytest.mark.parametrize(
    ("written", "event"),
    [
        (date(2020, 1, 2), datetime(2020, 1, 2, tzinfo=UTC)),
        (date(2031, 1, 2), in_new_york(2020, 1, 28, 16, 30)),  # a mistake of the company
        (None, in_new_york(2020, 1, 28, 16, 30)),
    ],
)
def test_a_fact_never_happens_after_it_is_told(
    index: Write, tmp_path: Path, written: date | None, event: datetime
) -> None:
    index({"report_date": written})
    assert set(events(tmp_path / "published")["event_at"]) == {event}


def test_a_notice_without_items_says_nothing(index: Write, tmp_path: Path) -> None:
    index({"items_raw": None}, {"accession_no": "second", "items_raw": "8.01"})
    assert events(tmp_path / "published")["accession"].to_list() == ["second"]


def test_hours_of_another_zone_are_refused(index: Write, tmp_path: Path) -> None:
    """If one day the index comes in other hours, the whole study would know things before time."""
    index(*({"accession_no": str(n), "accepted_at": in_new_york(2020, 1, 28, 2, n)} for n in range(5)))
    with pytest.raises(SourceError, match=r"part-00000.parquet: 5 hours of 5 are not of an office of New York"):
        events(tmp_path / "published")


@pytest.mark.parametrize("change", [{"knowledge_time_basis": "guessed"}, {"market_session": "lunch"}])
def test_a_word_that_nobody_explained_is_refused(index: Write, tmp_path: Path, change: dict[str, str]) -> None:
    index(change)
    with pytest.raises(SourceError, match=r"part-00000.parquet: it cannot be read"):
        events(tmp_path / "published")
