"""Files that somebody else wrote, read as if they wanted to do harm.

Nothing is taken out of a zip: its member is read where it is, up to a size that the source knows. A table comes with
the columns that its card promises and with numbers that a price or a date can have. Anything else is an error that
names the file, before a row of it reaches the disk.
"""

import re
import zipfile
import zlib
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from importlib import import_module
from pathlib import Path, PurePosixPath
from typing import IO, Any, Final

import polars as pl

from quantlab.errors import UserError

MEMBERS: Final = 1000  # files in one archive; the ones that we read have five at most
BLOCK: Final = 2**23  # bytes read at a time, and so the longest line that is accepted

# pyarrow says nothing of its types
_arrow: Any = import_module("pyarrow")
_csv: Any = import_module("pyarrow.csv")
_parquet: Any = import_module("pyarrow.parquet")
_KINDS: Final[Mapping[pl.DataType, Any]] = {
    pl.String(): _arrow.string(),
    pl.Date(): _arrow.date32(),
    pl.Int64(): _arrow.int64(),
    pl.Float64(): _arrow.float64(),
}

type Limits = Mapping[str, tuple[float, float] | tuple[date, date]]
DAYS: Final = date(1900, 1, 1), date(2100, 1, 1)
DOLLARS: Final = 0.0, 1e7  # per share; the most expensive one is near a million
SHARES: Final = 0.0, 1e11  # in one day; the record is under seven thousand millions


class ForeignFileError(UserError, ValueError):
    """What came is not what its source promises. The message says which file, and what is wrong with it."""


@contextmanager
def member(archive: Path, name: str, at_most: int) -> Generator[IO[bytes]]:
    """One file of a zip, open to be read. `at_most` is the largest size, in bytes, that it may say to have."""
    try:
        with zipfile.ZipFile(archive) as opened:
            inside = opened.infolist()
            _refuse_strange_names(archive, inside)
            found = [one for one in inside if one.filename == name]
            if len(found) != 1:
                raise ForeignFileError(f"{archive}: it has {len(found)} files called {name}, and should have one")
            if found[0].file_size > at_most:
                raise ForeignFileError(
                    f"{archive}: {name} would take {found[0].file_size} bytes, and it should take {at_most} at most"
                )
            with opened.open(found[0]) as content:  # it never gives more than it said, and its CRC tells if it lied
                yield content
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, OSError) as error:
        raise ForeignFileError(f"{archive}: {name} cannot be read: {error}") from error


def table(
    file: str,
    content: IO[bytes],
    header: Sequence[str],
    columns: Mapping[str, pl.DataType],
    limits: Limits | None = None,
    delimiter: str = ",",
) -> Iterator[pl.DataFrame]:
    """The `columns` of a table in plain text, some rows at a time. `header` is its whole first line, in order.

    A value out of its `limits`, both included, is an error of the file and not a rare price. A field with nothing is
    a missing one. In a table with tabs, a quote is one more letter.
    """
    first = content.readline(BLOCK).decode(errors="replace").rstrip("\r\n")
    if first.split(delimiter) != list(header):
        raise ForeignFileError(f"{file}: its columns are {first[:300]!r}, and should be {delimiter.join(header)!r}")
    try:
        reader = _csv.open_csv(
            content,
            read_options=_csv.ReadOptions(block_size=BLOCK, use_threads=False, column_names=list(header)),
            parse_options=_csv.ParseOptions(delimiter=delimiter, quote_char='"' if delimiter == "," else False),
            convert_options=_csv.ConvertOptions(
                column_types={name: _KINDS[kind] for name, kind in columns.items()},
                include_columns=list(columns),
                null_values=[""],
                strings_can_be_null=True,
            ),
        )
        for batch in reader:
            rows = pl.DataFrame(_arrow.Table.from_batches([batch])).select(
                pl.col(name).cast(kind) for name, kind in columns.items()
            )
            _refuse_impossible(file, rows, limits or {})
            yield rows
    except _arrow.ArrowInvalid as error:
        raise ForeignFileError(f"{file}: {error}") from error


def to_parquet(frames: Iterable[pl.DataFrame], place: Path) -> None:
    """Write them one after another, without having them all in memory. If one is refused, nothing stays."""
    writer: Any = None
    try:
        for frame in frames:
            rows = _arrow.table(frame)
            writer = writer or _parquet.ParquetWriter(place, rows.schema, compression="zstd")
            writer.write_table(rows)
    except BaseException:
        if writer:
            writer.close()
        place.unlink(missing_ok=True)
        raise
    if writer:
        writer.close()


def _refuse_strange_names(archive: Path, inside: Sequence[zipfile.ZipInfo]) -> None:
    if len(inside) > MEMBERS:
        raise ForeignFileError(f"{archive}: it has {len(inside)} files, and should have {MEMBERS} at most")
    for one in inside:
        path = PurePosixPath(one.filename)
        if path.is_absolute() or ".." in path.parts or re.search(r"[\\:\0]", one.filename):
            raise ForeignFileError(f"{archive}: {one.filename!r} is a place outside of its own folder")


def _refuse_impossible(file: str, rows: pl.DataFrame, limits: Limits) -> None:
    for name, (least, most) in limits.items():
        inside = pl.col(name).is_between(least, most)
        if rows[name].dtype.is_float():
            inside &= pl.col(name).is_not_nan()  # for the library, it is larger than any number
        wrong = rows.filter(~inside)
        if len(wrong):
            raise ForeignFileError(
                f"{file}: {len(wrong)} rows have an impossible '{name}', not between {least} and {most}: "
                f"the first one is {wrong.row(0)}"
            )
