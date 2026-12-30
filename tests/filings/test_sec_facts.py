"""Accounts of the companies: which figures are kept, and since when each one was known."""

import zipfile
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from quantlab import download
from quantlab.contracts.tables import TABLES, Table, check
from quantlab.errors import ConfigError
from quantlab.sources import sec_facts
from quantlab.sources._untrusted import SourceError
from quantlab.sources.sec_facts import SPEC, direct

type Publish = Callable[..., Path]
APPLE, OTHER = "0000320193-26-000001", "0001067983-26-000001"
REPORT = {
    "adsh": APPLE, "cik": "320193", "name": "APPLE INC", "form": "10-Q", "period": "20260630", "filed": "20260805",
    "accepted": "2026-08-05 16:07:00.0", "prevrpt": "0", "instance": "aapl-20260630.xml",
}  # fmt: skip
FIGURE = {
    "adsh": APPLE, "tag": "Assets", "version": "us-gaap/2026", "ddate": "20260630", "qtrs": "0", "uom": "USD",
    "segments": "", "coreg": "", "value": "1000.0000", "footnote": "",
}  # fmt: skip


def written(usual: dict[str, str], rows: tuple[dict[str, Any], ...]) -> str:
    lines = [usual.keys(), *((usual | row).values() for row in rows)]
    return "".join("\t".join(line) + "\n" for line in lines)


@pytest.fixture
def publish(tmp_path: Path) -> Publish:
    """A folder with one quarter, from what a test cares about of its reports and of their figures."""

    def write(*figures: dict[str, Any], reports: tuple[dict[str, Any], ...] = ({},), quarter: str = "2026q3") -> Path:
        with zipfile.ZipFile(tmp_path / f"{quarter}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("readme.htm", "<html>")
            archive.writestr("sub.txt", written(REPORT, reports))
            archive.writestr("num.txt", written(FIGURE, figures))
        return tmp_path

    return write


def facts(folder: Path) -> pl.DataFrame:
    frames = [check(table, rows) for table, rows in SPEC.normalize(folder)]
    assert {table for table, _ in SPEC.normalize(folder)} == {Table.FUNDAMENTAL_FACT}
    return pl.concat(frames)


@pytest.mark.parametrize(
    ("accepted", "filed", "known", "basis", "guessed"),
    [  # the first four are real ones
        ("2026-07-22 21:16", "20260723", "2026-07-23 13:30", "edgar_next_business_day", True),
        ("2026-08-05 16:07", "20260805", "2026-08-05 20:08", "edgar_accepted", False),
        ("2026-01-28 17:31", "20260128", "2026-01-28 22:32", "edgar_accepted", False),
        ("2020-03-05 16:31", "20200302", "2020-03-05 21:32", "edgar_accepted", False),
        ("2024-11-01 21:00", "20241104", "2024-11-04 14:30", "edgar_next_business_day", True),
    ],
    ids=["at night", "after the close", "very late and the same day", "with an older date", "over a change of clocks"],
)
def test_a_report_is_known_when_the_sec_shows_it(
    publish: Publish, accepted: str, filed: str, known: str, basis: str, *, guessed: bool
) -> None:
    report = {"accepted": f"{accepted}:00.0", "filed": filed}
    row = facts(publish({"ddate": f"{filed[:4]}0131"}, reports=(report,))).row(0, named=True)
    moment = datetime.fromisoformat(f"{known}+00:00")
    assert (row["available_at"], row["time_basis"], row["is_estimated"]) == (moment, basis, guessed)
    assert row["published_at"] < moment


def test_only_the_figures_of_the_whole_company_stay(publish: Publish) -> None:
    folder = publish(
        {},
        {"tag": "Revenues", "qtrs": "1", "value": "250"},
        {"tag": "Revenues", "qtrs": "3", "value": "700"},
        {"tag": "Revenues", "qtrs": "4", "ddate": "20250630", "value": "900"},
        {"segments": "BusinessSegments=Phones;", "value": "1"},
        {"coreg": "ASubsidiary", "value": "2"},
        {"uom": "EUR", "value": "3"},
        {"ddate": "20250930", "value": ""},  # the company says that there is nothing to say
        {"tag": "Goodwill", "value": "4"},
        {"tag": "Revenues", "qtrs": "8", "value": "5"},
        {"version": APPLE, "ddate": "20241231", "value": "6"},  # a meaning that the company invented
        {"adsh": OTHER, "value": "7"},
        reports=({}, {"adsh": OTHER, "cik": "1067983", "form": "20-F"}),
    )
    assert facts(folder).select("cik", "accession", "tag", "period_end", "quarters", "unit", "value").rows() == [
        (320193, APPLE, "Assets", date(2026, 6, 30), 0, "USD", 1000.0),
        (320193, APPLE, "Revenues", date(2026, 6, 30), 1, "USD", 250.0),
        (320193, APPLE, "Revenues", date(2026, 6, 30), 3, "USD", 700.0),
        (320193, APPLE, "Revenues", date(2025, 6, 30), 4, "USD", 900.0),
    ]


def test_a_correction_is_another_row_and_the_first_one_stays(publish: Publish) -> None:
    folder = publish(
        {},
        {"adsh": "corrected", "value": "900"},
        reports=({}, {"adsh": "corrected", "form": "10-Q/A", "accepted": "2026-09-10 10:00:00.0", "filed": "20260910"}),
    )
    assert facts(folder).select("accession", "value", pl.col("available_at").dt.month()).rows() == [
        (APPLE, 1000.0, 8),
        ("corrected", 900.0, 9),
    ]


def test_a_report_that_is_in_two_quarters_counts_once(publish: Publish) -> None:
    publish({}, quarter="2026q2")
    assert len(facts(publish({}))) == 1


def test_a_month_that_had_not_come_is_a_mistake(publish: Publish) -> None:
    """The dates are rounded to the end of a month, so the one of the report may still be a few days ahead."""
    folder = publish({"ddate": "20260831"}, {"ddate": "20260930"}, {"ddate": "20620630"})
    assert facts(folder).select("period_end", pl.col("event_at") <= pl.col("published_at")).rows() == [
        (date(2026, 8, 31), True)
    ]


def test_what_was_only_known_later_reaches_no_table(publish: Publish) -> None:
    """`prevrpt` says that a report was corrected afterwards, and `frame` which figure was the last one."""
    for spec in TABLES.values():
        assert not {"prevrpt", "frame"} & set(spec.schema())
    one = facts(publish({}, reports=({"prevrpt": "0"},)))
    assert facts(publish({}, reports=({"prevrpt": "1"},))).equals(one)
    assert set(one.columns) == set(TABLES[Table.FUNDAMENTAL_FACT].schema())


@pytest.mark.parametrize("size", [300, 1_000, 2**20])
def test_the_size_of_the_pieces_changes_nothing(publish: Publish, monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    folder = publish(*({"ddate": f"{year}1231", "value": str(year)} for year in range(1990, 2026)))
    monkeypatch.setattr(sec_facts, "PIECE", size)
    assert facts(folder)["value"].to_list() == list(range(1990, 2026))


@pytest.mark.parametrize(
    ("place", "change"),
    [
        ("num", {"value": "many"}),
        ("num", {"value": "1e999"}),
        ("num", {"value": "nan"}),
        ("num", {"qtrs": "one"}),
        ("num", {"ddate": "20261350"}),
        ("num", {"footnote": "x\ty\tz"}),
        ("num", {"footnote": "word " * 300}),
        ("sub", {"accepted": "yesterday"}),
        ("sub", {"accepted": ""}),
        ("sub", {"filed": "20260230"}),
        ("sub", {"cik": "Apple"}),
    ],
)
def test_a_table_that_makes_no_sense_is_named(
    publish: Publish, monkeypatch: pytest.MonkeyPatch, place: str, change: dict[str, str]
) -> None:
    monkeypatch.setattr(sec_facts, "PIECE", 1_000)
    folder = publish(change if place == "num" else {}, reports=(change if place == "sub" else {},))
    with pytest.raises(SourceError, match=r"^2026q3\.zip: ") as refused:
        facts(folder)
    assert not set(change.values()) & set(str(refused.value).split())
    assert "word" not in str(refused.value)


def test_a_table_without_one_of_its_columns_is_named(publish: Publish, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(FIGURE, "coreg")
    with pytest.raises(SourceError, match=r"2026q3.zip: num.txt does not have the columns coreg"):
        facts(publish({}))


def test_a_zip_without_its_tables_is_named(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "2026q3.zip", "w") as archive:
        archive.writestr("../sub.txt", "adsh")
    with pytest.raises(SourceError, match=r"2026q3.zip: it should have one sub.txt inside"):
        facts(tmp_path)


def test_without_a_contact_nobody_asks_the_sec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUANTLAB_SEC_CONTACT", raising=False)
    monkeypatch.setattr(download, "TRANSPORT", httpx.MockTransport(lambda _: pytest.fail("something was asked")))
    with pytest.raises(ConfigError, match="QUANTLAB_SEC_CONTACT"):
        direct("2026q4", tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_contact_goes_to_the_sec_and_to_nobody_else(
    publish: Publish, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = publish({}, quarter="published") / "published.zip"
    asked: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200, content=file.read_bytes())

    monkeypatch.setenv("QUANTLAB_SEC_CONTACT", "someone@example.org")
    monkeypatch.setattr(download, "TRANSPORT", httpx.MockTransport(answer))
    card = direct("2026q4", tmp_path / "new")
    assert (tmp_path / "new/2026q4.zip").read_bytes() == file.read_bytes()
    assert card.name == "2026q4.zip"
    assert card.sha1
    (request,) = asked
    assert (request.url.scheme, request.url.host) == ("https", "www.sec.gov")
    assert request.headers["User-Agent"] == "someone@example.org"

    def elsewhere(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(302, headers={"Location": "https://other.example/2026q4.zip"})

    monkeypatch.setattr(download, "TRANSPORT", httpx.MockTransport(elsewhere))
    with pytest.raises(download.DownloadError, match="302"):
        direct("2027q1", tmp_path / "new")
    assert {request.url.host for request in asked} == {"www.sec.gov"}
    assert [file.name for file in (tmp_path / "new").iterdir()] == ["2026q4.zip"]


@pytest.mark.parametrize("quarter", ["2026", "2026q5", "../2026q4", "2026q4/x"])
def test_a_quarter_that_does_not_exist_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quarter: str
) -> None:
    monkeypatch.setenv("QUANTLAB_SEC_CONTACT", "someone@example.org")
    with pytest.raises(ConfigError, match="is not a quarter"):
        direct(quarter, tmp_path)


def test_what_the_sec_answers_is_checked_before_it_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUANTLAB_SEC_CONTACT", "someone@example.org")
    page = httpx.MockTransport(lambda _: httpx.Response(200, content=b"<html>Undeclared automated tool</html>"))
    monkeypatch.setattr(download, "TRANSPORT", page)
    with pytest.raises(SourceError, match=r"2026q4.zip"):
        direct("2026q4", tmp_path)
    assert not list(tmp_path.iterdir())
