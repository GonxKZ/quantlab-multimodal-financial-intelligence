"""From files with the notices of everybody to one text per notice and company, known at its hour."""

import hashlib
import logging
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from tokenizers import Tokenizer

from quantlab.contracts.tables import Table, check
from quantlab.sources import kl3m_text
from quantlab.sources._untrusted import SourceError
from quantlab.sources.kl3m_text import LONGEST, SPEC

type Write = Callable[..., Path]

APPLE, BERKSHIRE, STRANGER = "0000320193", "0001067983", "0000999999"


def in_new_york(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ZoneInfo("America/New_York")).astimezone(UTC)


def reduced(original: Path) -> pl.DataFrame:
    assert SPEC.reduce
    smaller = original.with_suffix(".small")
    SPEC.reduce(original, smaller)
    return pl.read_parquet(smaller)


def told(tokenizer: Tokenizer, rows: pl.DataFrame) -> list[str]:
    return [tokenizer.decode(tokens) for tokens in rows["tokens"].to_list()]


@pytest.mark.usefixtures("listing")
def test_only_the_notices_of_the_listed_companies_are_kept(shard: Write) -> None:
    rows = reduced(
        shard(
            {"accession": "mine"},
            {"accession": "of a stranger", "ciks": [STRANGER]},
            {"accession": "shared", "ciks": [STRANGER, BERKSHIRE]},
            {"accession": "of a foreign company", "form": "6-K", "document_type": "6-K"},
            {"accession": "too old", "filing_date": date(2010, 12, 31)},
            {"accession": "corrected", "form": "8-K/A", "document_type": "8-K/A"},
        )
    )
    assert rows["accession"].to_list() == ["mine", "shared", "corrected"]
    assert rows["ciks"].to_list() == [[320193], [999999, 1067983], [320193]]


@pytest.mark.usefixtures("listing")
@pytest.mark.parametrize(
    ("attached", "kept"),
    [
        (["8-K", "EX-10.1", "EX-99.1", "EX-99.2"], "EX-99.1"),
        (["8-K", "EX-99.02", "EX-99.01"], "EX-99.02"),  # the first that was attached, whatever its number
        (["8-K", "EX-10.1"], "8-K"),
        (["EX-10.1", "8-K"], "8-K"),
        (["EX-99"], "EX-99"),  # the form went to the file before this one
        (["EX-10.1"], None),
    ],
)
def test_a_notice_speaks_with_its_press_release_or_with_its_form(
    shard: Write, attached: list[str], kept: str | None
) -> None:
    rows = reduced(shard(*({"document_type": kind, "text": "some words " * 9} for kind in attached)))
    assert rows["document_type"].to_list() == ([kept] if kept else [])


@pytest.mark.usefixtures("listing")
def test_the_beginning_of_a_long_text_is_enough(shard: Write, bytewise: Tokenizer) -> None:
    long = "a word " * LONGEST
    rows = reduced(shard({"text": long}, {"text": "short", "accession": "another"}))
    assert told(bytewise, rows) == [long[:LONGEST], "short"]


@pytest.mark.usefixtures("listing")
def test_the_texts_of_every_group_of_rows_go_with_their_notice(
    shard: Write, bytewise: Tokenizer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kl3m_text, "BLOCK", 3)
    owners = [APPLE if n % 4 else STRANGER for n in range(11)]
    documents = [{"accession": f"notice {n}", "ciks": [cik], "text": f"text {n}"} for n, cik in enumerate(owners)]
    rows = reduced(shard(*documents))
    assert rows["accession"].to_list() == [f"notice {n}" for n in range(11) if n % 4]
    assert told(bytewise, rows) == [f"text {n}" for n in range(11) if n % 4]


@pytest.mark.usefixtures("listing")
def test_the_index_and_the_tokenizer_stay_whole(index: Write, bytewise: Tokenizer, tmp_path: Path) -> None:
    words = tmp_path / "tokenizer.json"
    bytewise.save(str(words))
    assert SPEC.reduce
    for file in (words, index({})):
        SPEC.reduce(file, copy := file.with_suffix(".small"))
        assert copy.read_bytes() == file.read_bytes()


def broken(file: Path, how: str) -> None:
    whole = file.read_bytes()
    middle = len(whole) // 3
    if how == "another kind of file":
        file.write_bytes(b"<html>" + whole)
    elif how == "cut":
        file.write_bytes(whole[: len(whole) // 2])
    elif how == "scratched":
        file.write_bytes(whole[:middle] + bytes(400) + whole[middle + 400 :])
    elif how == "another table":
        pl.DataFrame({"tokens": ["rm -rf ~"], "accession": ["../../etc"]}).write_parquet(file)
    elif how == "a number that is no token":
        rows = pl.read_parquet(file)
        rows.with_columns(tokens=pl.lit([-5], pl.List(pl.Int64))).write_parquet(file)
    elif how == "a company that is no number":
        rows = pl.read_parquet(file)
        rows.with_columns(ciks=pl.lit(["; rm -rf ~"], pl.List(pl.String))).write_parquet(file)


@pytest.mark.usefixtures("listing")
@pytest.mark.parametrize(
    "how",
    [
        "another kind of file",
        "cut",
        "scratched",
        "another table",
        "a number that is no token",
        "a company that is no number",
        "more than fits in memory",
    ],
)
def test_a_broken_or_hostile_file_is_named_and_leaves_nothing(
    shard: Write, how: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rumour = "the merger with Umbrella"
    file = shard(*({"text": f"{rumour} {n} " * 99, "accession": f"{rumour} {n}"} for n in range(40)))
    monkeypatch.setitem(kl3m_text.NAMES, file.name, "texts/00005.parquet")
    broken(file, how)
    if how == "more than fits in memory":
        monkeypatch.setattr("quantlab.sources._untrusted.LARGEST", 10_000)
    before = sorted(file.parent.iterdir())
    assert SPEC.reduce
    with caplog.at_level(logging.DEBUG), pytest.raises(SourceError, match="texts/00005") as refused:
        SPEC.reduce(file, file.with_suffix(".small"))
    assert sorted(file.parent.iterdir()) == before
    assert "Umbrella" not in f"{refused.value} {caplog.text}"
    assert "rm -rf" not in str(refused.value)
    # the message of the library could repeat what the file says, so it does not come along
    assert refused.value.__suppress_context__ or refused.value.__context__ is None


def folder_with(tmp_path: Path, shard: Write, index: Write, bytewise: Tokenizer) -> Callable[..., Path]:
    """A folder as `fetch_source` leaves it."""

    def build(documents: list[dict[str, Any]], notices: list[dict[str, Any]]) -> Path:
        folder = tmp_path / "raw"
        for place, original in (
            ("texts/00005.parquet", shard(*documents)),
            ("filings/part-00000.parquet", index(*notices)),
        ):
            (folder / place).parent.mkdir(parents=True, exist_ok=True)
            assert SPEC.reduce
            SPEC.reduce(original, folder / place)
        bytewise.save(str(folder / "tokenizer.json"))
        return folder

    return build


@pytest.fixture
def raw(tmp_path: Path, shard: Write, index: Write, bytewise: Tokenizer, listing: object) -> Callable[..., Path]:
    return folder_with(tmp_path, shard, index, bytewise)


def documents(folder: Path) -> pl.DataFrame:
    ((table, rows),) = SPEC.normalize(folder)
    assert table == Table.DOCUMENT
    return check(Table.DOCUMENT, rows)


FORM = """UNITED STATES
SECURITIES AND EXCHANGE COMMISSION
| [ ] | Pre-commencement communications pursuant to Rule 13e-4(c) under the Exchange Act (17 CFR 240.13e-4(c)) |
| --- | --- |
Item 5.02 Departure of Directors or Certain Officers.
On January 27, 2020 the finance chief left.
Item 9.01 Financial Statements and Exhibits.
99.1 Press release
SIGNATURES
/s/ Somebody"""


def test_a_text_is_known_at_the_hour_of_its_notice(raw: Callable[..., Path]) -> None:
    night = {
        "accession_no": "at night",
        "accepted_at": in_new_york(2020, 1, 28, 21, 16),
        "knowledge_date": in_new_york(2020, 1, 29, 9, 30),
        "knowledge_estimated": True,
        "knowledge_time_basis": "next_business_day_dissemination",
    }
    lost = {"accession": "not in the index", "filing_date": date(2020, 1, 31), "text": "A third text."}  # a Friday
    rows = documents(raw([{"text": FORM}, {"accession": "at night", "text": "Another text."}, lost], [{}, night])).sort(
        "available_at"
    )
    assert rows["text"].to_list() == [
        "Departure of Directors or Certain Officers.\nOn January 27, 2020 the finance chief left.",
        "Another text.",
        "A third text.",
    ]
    assert rows["available_at"].to_list() == [
        in_new_york(2020, 1, 28, 16, 30),
        in_new_york(2020, 1, 29, 9, 30),
        in_new_york(2020, 2, 3, 9, 30),
    ]
    assert rows["published_at"].to_list() == [in_new_york(2020, 1, 28, 16, 30), in_new_york(2020, 1, 28, 21, 16), None]
    assert rows["time_basis"].to_list() == ["edgar_accepted", "edgar_next_business_day", "next_session_open"]
    assert rows["is_estimated"].to_list() == [False, True, True]
    for name, text in rows.select("document_id", "text").iter_rows():
        assert name == hashlib.sha256(text.encode()).hexdigest()


def test_a_notice_of_two_companies_reaches_both(raw: Callable[..., Path]) -> None:
    rows = documents(raw([{"ciks": [APPLE, STRANGER, BERKSHIRE]}], [{}]))
    assert rows.select("cik", "accession").rows() == [
        (320193, "0000320193-20-000001"),
        (1067983, "0000320193-20-000001"),
    ]
    assert rows["document_id"].n_unique() == 1


def test_a_text_sent_twice_at_the_same_moment_is_one(raw: Callable[..., Path]) -> None:
    again = {"accession": "again"}
    rows = documents(raw([{}, again, {"accession": "later"}], [{}, {"accession_no": "again"}]))
    assert rows["accession"].to_list() == ["0000320193-20-000001", "later"]


def test_a_picture_in_place_of_a_press_release_leaves_the_word_to_the_form(raw: Callable[..., Path]) -> None:
    picture = {"document_type": "EX-99.1", "text": "Exhibit 99.1"}
    assert documents(raw([{"text": FORM}, picture], [{}]))["text"].str.contains("finance chief").all()


def test_a_notice_split_between_two_files_speaks_once(raw: Callable[..., Path], shard: Write) -> None:
    folder = raw([{"text": FORM}], [{}])
    assert SPEC.reduce
    release = shard({"document_type": "EX-99.1", "text": "The finance chief leaves. " * 9}, name="texts/00006.parquet")
    SPEC.reduce(release, folder / "texts/00006.parquet")
    rows = documents(folder)
    assert len(rows) == 1
    assert rows["text"][0].startswith("The finance chief leaves.")


def test_a_longer_list_of_companies_asks_for_the_texts_again(
    raw: Callable[..., Path], listing: Callable[..., None]
) -> None:
    folder = raw([{}], [{}])
    listing(320193)  # a shorter list needs nothing new
    assert len(documents(folder)) == 1
    listing(320193, 1067983, 789019)
    with pytest.raises(SourceError, match=r"00005.parquet: it was reduced without 1 companies"):
        documents(folder)


def test_a_text_never_becomes_an_order_a_path_or_a_message(
    raw: Callable[..., Path], tmp_path: Path, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    hostile = (
        f"$(touch {tmp_path}/owned); `touch {tmp_path}/owned`\n../../../../etc/passwd\n%s %n {{0}} \\x1b[2J </script>"
    )
    documents_there = [{"text": hostile}, {"accession": f"../../{'a' * 40}", "text": hostile}]
    folder = raw(documents_there, [{}])
    before = sorted(tmp_path.rglob("*"))
    with caplog.at_level(logging.DEBUG):
        rows = documents(folder)
    assert len(rows) == 2
    assert rows["text"].str.contains("touch", literal=True).all()  # it is data, and stays data
    assert sorted(tmp_path.rglob("*")) == before
    said = caplog.text + "".join(capfd.readouterr())
    assert "touch" not in said
    assert "passwd" not in said


def test_a_tokenizer_that_does_not_know_the_words_is_refused(raw: Callable[..., Path]) -> None:
    folder = raw([{"tokens": [70_000] * 60}], [{}])
    with pytest.raises(SourceError, match=r"tokenizer.json: the texts have tokens that it does not know"):
        documents(folder)
    (folder / "tokenizer.json").write_text("{}")
    with pytest.raises(SourceError, match=r"tokenizer.json: it cannot be read"):
        documents(folder)


def test_the_real_card_names_every_file_once() -> None:
    names = [file.name for file in SPEC.card.files]
    assert len(names) == len(set(names)) == 72 + 36 + 1
    assert kl3m_text.NAMES["9df7c7431fafda4697b5a27ef833e706b01b92c2876ba89b763272f4299d95c6"] == "tokenizer.json"
