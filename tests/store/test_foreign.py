"""What somebody with bad intentions could send. Each case is refused with the name of the file, and nothing is kept."""

import io
import struct
import zipfile
from collections.abc import Callable
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from quantlab.store.foreign import ForeignFileError, member, table, to_parquet

HEADER = ("date", "symbol", "close", "note")
COLUMNS: dict[str, pl.DataType] = {"date": pl.Date(), "symbol": pl.String(), "close": pl.Float64()}
LIMITS = {"date": (date(1960, 1, 1), date(2030, 1, 1)), "close": (0.0, 1e7)}
GOOD = "date,symbol,close,note\n2015-01-02,A,1.5,\n2015-01-02,B,,x\n"


def zipped(file: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return file


def read(archive: Path) -> bytes:
    with member(archive, "prices.csv", at_most=2**20) as content:
        return content.read()


def test_a_member_is_read_without_taking_it_out(tmp_path: Path) -> None:
    archive = zipped(tmp_path / "a.zip", {"prices.csv": GOOD.encode(), "folder/readme.htm": b"hello"})
    assert read(archive) == GOOD.encode()
    assert list(tmp_path.iterdir()) == [archive]


@pytest.mark.parametrize("name", ["../../evil", "/etc/evil", "a/../../evil", "..\\evil", "C:evil"])
def test_a_zip_that_writes_outside_its_folder_is_refused(tmp_path: Path, name: str) -> None:
    archive = zipped(tmp_path / "a.zip", {"prices.csv": GOOD.encode(), name: b"x"})
    with pytest.raises(ForeignFileError, match=r"a\.zip: .*evil.* is a place outside"):
        read(archive)
    assert list(tmp_path.iterdir()) == [archive]


def test_a_zip_that_grows_without_end_is_refused(tmp_path: Path) -> None:
    archive = zipped(tmp_path / "a.zip", {"prices.csv": bytes(2**25)})
    assert archive.stat().st_size < 2**16
    with pytest.raises(ForeignFileError, match=r"a\.zip: prices\.csv would take 33554432 bytes"):
        read(archive)


def test_a_zip_that_lies_about_its_size_is_refused(tmp_path: Path) -> None:
    """The size is written twice, next to the file and in the index of the end."""
    archive = zipped(tmp_path / "a.zip", {"prices.csv": bytes(2**25)})
    lie = archive.read_bytes().replace(struct.pack("<I", 2**25), struct.pack("<I", 1000))
    archive.write_bytes(lie)
    with pytest.raises(ForeignFileError, match=r"a\.zip: prices\.csv cannot be read"):
        read(archive)


def test_a_zip_with_too_many_files_is_refused(tmp_path: Path) -> None:
    archive = zipped(tmp_path / "a.zip", {f"{n}": b"" for n in range(1001)} | {"prices.csv": b""})
    with pytest.raises(ForeignFileError, match="it has 1002 files"):
        read(archive)


def half(whole: bytes) -> bytes:
    return whole[: len(whole) // 2]


def a_web_page(_: bytes) -> bytes:
    return b"<html>not found</html>"


def without_its_file(whole: bytes) -> bytes:
    return whole.replace(b"prices.csv", b"prizes.csv")


@pytest.mark.parametrize(
    ("break_it", "reason"),
    [(half, "cannot be read"), (a_web_page, "cannot be read"), (without_its_file, "it has 0 files called")],
)
def test_what_is_not_the_expected_zip_is_refused(
    tmp_path: Path, break_it: Callable[[bytes], bytes], reason: str
) -> None:
    archive = zipped(tmp_path / "a.zip", {"prices.csv": GOOD.encode()})
    archive.write_bytes(break_it(archive.read_bytes()))
    with pytest.raises(ForeignFileError, match=rf"a\.zip: .*{reason}|a\.zip: {reason}"):
        read(archive)


def rows_of(text: str) -> pl.DataFrame:
    return pl.concat(table("prices.csv", io.BytesIO(text.encode()), HEADER, COLUMNS, LIMITS))


def test_only_the_wanted_columns_are_kept() -> None:
    expected = {"date": [date(2015, 1, 2)] * 2, "symbol": ["A", "B"], "close": [1.5, None]}
    assert rows_of(GOOD).equals(pl.DataFrame(expected, schema=COLUMNS))


def test_a_quote_is_a_letter_in_a_table_with_tabs() -> None:
    text = 'date\tsymbol\tclose\tnote\n2015-01-02\t"A\t1\t\n2015-01-02\tB"\t2\t\n'
    rows = pl.concat(table("sub.txt", io.BytesIO(text.encode()), HEADER, COLUMNS, LIMITS, delimiter="\t"))
    assert rows["symbol"].to_list() == ['"A', 'B"']


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (GOOD.replace("date,symbol", "symbol,date"), "its columns are 'symbol,date,close,note'"),
        (GOOD.replace("close", "adj_close"), "its columns are"),
        (GOOD.replace(",note", ""), "its columns are"),
        ("", "its columns are ''"),
        (GOOD.replace("1.5", "1,5"), "Expected 4 columns, got 5"),
        (GOOD.replace("1.5", "=1+1"), "invalid value"),
        (GOOD.replace("1.5", "-1.5"), "1 rows have an impossible 'close'"),
        (GOOD.replace("1.5", "nan"), "1 rows have an impossible 'close'"),
        (GOOD.replace("1.5", "inf"), "1 rows have an impossible 'close'"),
        (GOOD.replace("1.5", "1e300"), "1 rows have an impossible 'close'"),
        (GOOD.replace("2015-01-02,A", "9999-12-31,A"), "1 rows have an impossible 'date'"),
        (GOOD.replace("2015-01-02,A", "02/01/2015,A"), "invalid value"),
    ],
    ids=["order", "name", "missing", "empty", "comma", "formula", "negative", "nan", "inf", "huge", "year", "date"],
)
def test_a_table_with_other_columns_or_impossible_numbers_is_refused(tmp_path: Path, text: str, reason: str) -> None:
    with pytest.raises(ForeignFileError, match=r"^prices\.csv: ") as refused:
        rows_of(text)
    assert reason in str(refused.value)
    place = tmp_path / "prices.parquet"
    with pytest.raises(ForeignFileError):
        to_parquet(table("prices.csv", io.BytesIO(text.encode()), HEADER, COLUMNS, LIMITS), place)
    assert not list(tmp_path.iterdir())


def test_what_came_before_a_bad_row_is_not_kept(tmp_path: Path) -> None:
    """The first block of the file is right and already on its way to the disk when the bad one arrives."""
    many = "2015-01-02,A,1.5,\n" * (2**23 // 18 + 10)
    text = GOOD + many + "2015-01-02,A,-1,\n"
    blocks = 0

    def counted() -> object:
        nonlocal blocks
        for frame in table("prices.csv", io.BytesIO(text.encode()), HEADER, COLUMNS, LIMITS):
            blocks += 1
            yield frame

    with pytest.raises(ForeignFileError, match="impossible 'close'"):
        to_parquet(counted(), tmp_path / "prices.parquet")  # type: ignore[arg-type]
    assert blocks == 1
    assert not list(tmp_path.iterdir())


def test_a_table_goes_to_parquet_as_it_is(tmp_path: Path) -> None:
    to_parquet(table("prices.csv", io.BytesIO(GOOD.encode()), HEADER, COLUMNS, LIMITS), tmp_path / "prices")
    assert pl.read_parquet(tmp_path / "prices").equals(rows_of(GOOD))
