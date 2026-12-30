"""A broken or malicious file ends in one error that names it, and writes nothing anywhere."""

import struct
import zipfile
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from quantlab.errors import UserError
from quantlab.sources import _untrusted
from quantlab.sources._untrusted import SourceError, measured, member, reading, table

WORDS = b"date,value\n2020-01-02,1.5\n"


def packed(folder: Path, entries: list[tuple[str, bytes]]) -> Path:
    file = folder / "rates.zip"
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return file


def whole(file: Path, name: str = "rates.csv", largest: int = 1000) -> bytes:
    with reading(file.name), member(file, name, largest) as content:
        return content.read()


def test_the_file_that_is_asked_for_comes_out(tmp_path: Path) -> None:
    file = packed(tmp_path, [("readme.txt", b"hello"), ("rates.csv", WORDS)])
    assert whole(file) == WORDS
    assert whole(file, largest=len(WORDS)) == WORDS
    assert measured(file) == file


@pytest.mark.parametrize("names", [["../rates.csv"], ["/etc/rates.csv"], ["other.csv"], [], ["rates.csv", "rates.csv"]])
@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_another_name_inside_is_not_the_file(tmp_path: Path, names: list[str]) -> None:
    file = packed(tmp_path, [(name, WORDS) for name in names])
    with pytest.raises(SourceError, match=r"rates.zip: it should have one rates.csv inside"):
        whole(file)


def test_nothing_is_written_under_a_name_that_the_zip_brings(tmp_path: Path) -> None:
    inside = tmp_path / "a/b"
    inside.mkdir(parents=True)
    file = packed(inside, [("../../owned.csv", WORDS), ("rates.csv", WORDS)])
    whole(file)
    measured(file)
    assert sorted(path for path in tmp_path.rglob("*") if path.is_file()) == [file]


def lying(file: Path, says: int) -> Path:
    """The same zip, declaring another size for its first file, at its head and in the list at the end."""
    data = bytearray(file.read_bytes())
    data[22:26] = struct.pack("<I", says)
    place = data.index(b"PK\x01\x02")
    data[place + 24 : place + 28] = struct.pack("<I", says)
    file.write_bytes(data)
    return file


def test_too_much_content_is_stopped_while_it_is_read(tmp_path: Path) -> None:
    bomb = packed(tmp_path, [("rates.csv", bytes(5_000_000))])
    assert bomb.stat().st_size < 10_000
    with pytest.raises(SourceError, match=r"rates.zip: rates.csv takes more than the 1000 bytes expected"):
        whole(bomb)
    with pytest.raises(SourceError, match=r"rates.zip: what it has inside takes more"):
        measured(bomb, 1000)
    # the sum counts: many files that fit one by one
    many = packed(tmp_path, [(f"{n}.xml", bytes(400)) for n in range(5)])
    with pytest.raises(SourceError, match=r"rates.zip: what it has inside takes more"):
        measured(many, 1000)


def test_what_a_zip_says_about_its_size_decides_nothing(tmp_path: Path) -> None:
    """Less than the truth hides a bomb, and its sum does not match. More than the truth would refuse a good file."""
    with pytest.raises(SourceError, match=r"rates.zip: it cannot be read"):
        whole(lying(packed(tmp_path, [("rates.csv", bytes(5_000_000))]), 10))
    assert whole(lying(packed(tmp_path, [("rates.csv", WORDS)]), 4_000_000_000)) == WORDS


@pytest.mark.parametrize("content", [b"", b"PK\x03\x04", b"<html>not today</html>"], ids=["empty", "cut", "web page"])
def test_what_is_not_a_zip_is_named(tmp_path: Path, content: bytes) -> None:
    file = tmp_path / "rates.zip"
    file.write_bytes(content)
    with pytest.raises(SourceError, match=r"^rates.zip: it cannot be read \(BadZipFile\)$"):
        whole(file)


def test_a_scratched_zip_is_refused(tmp_path: Path) -> None:
    file = tmp_path / "rates.zip"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("rates.csv", WORDS)
    file.write_bytes(file.read_bytes().replace(b"1.5", b"9.5"))
    with pytest.raises(SourceError, match=r"rates.zip: it cannot be read"):
        whole(file)


COLUMNS = {"day": pl.Date(), "value": pl.Float64()}


def test_a_table_is_read_if_it_has_the_columns(tmp_path: Path) -> None:
    file = tmp_path / "rates.parquet"
    rows = pl.DataFrame({"value": [1.5], "day": [date(2020, 1, 2)], "more": ["x"]})
    rows.write_parquet(file)
    assert table(file, COLUMNS).collect().equals(rows.select("day", "value"))
    rows.with_columns(pl.col("value").cast(pl.String)).write_parquet(file)
    with pytest.raises(SourceError, match=r"^rates.parquet: it is not the expected table, look at value$"):
        table(file, COLUMNS)
    with pytest.raises(SourceError, match=r"^rates of today: it is not the expected table"):
        table(file, COLUMNS, "rates of today")


def test_a_table_that_would_fill_the_memory_is_not_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A billion times the same number takes a few bytes on the disk."""
    file = tmp_path / "rates.parquet"
    pl.DataFrame({"value": pl.zeros(3_000_000, eager=True)}).write_parquet(file, row_group_size=3_000_000)
    assert file.stat().st_size < 50_000
    monkeypatch.setattr(_untrusted, "LARGEST", 20_000_000)
    with pytest.raises(SourceError, match=r"rates.parquet: it asks for more memory"):
        table(file, {"value": pl.Float64()})


def test_an_error_does_not_repeat_what_the_file_says() -> None:
    class PanicException(BaseException):
        """What a library in Rust raises when it gives up."""

    for kind in (ValueError, OSError, Exception, PanicException):
        with pytest.raises(SourceError) as refused, reading("notice.txt"):
            raise kind("the merger")
        assert str(refused.value) == f"notice.txt: it cannot be read ({kind.__name__})"
        assert refused.value.__suppress_context__


def test_a_mistake_of_ours_is_not_the_fault_of_the_file() -> None:
    for error in (KeyboardInterrupt, TypeError, KeyError):
        with pytest.raises(error), reading("notice.txt"):
            raise error
    with pytest.raises(UserError, match="another reason"), reading("notice.txt"):
        raise SourceError("another reason")
