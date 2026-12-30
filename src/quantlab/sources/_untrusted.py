"""Files that somebody else wrote: each one is what it should be, or an error says which one is not.

No message repeats what a file holds. It may be the text of a notice, and anybody can write one of those.
"""

import io
import zlib
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any, cast
from zipfile import BadZipFile, ZipFile

import polars as pl
from pyarrow import parquet
from python_calamine import CalamineError

from quantlab.errors import UserError

LARGEST = 2 * 2**30  # bytes in memory that one piece of a file may ask for
BROKEN = (ValueError, OSError, EOFError, RuntimeError, BadZipFile, zlib.error, CalamineError, pl.exceptions.PolarsError)


class SourceError(UserError):
    """A file of a source that is broken, or that is not what its publisher used to give."""


@contextmanager
def reading(name: str) -> Generator[None]:
    """Whatever a library finds wrong ends in the same error, with the name of the file and without its contents."""
    try:
        yield
    except BaseException as error:
        # libraries written in Rust raise a bare `Exception`, and what is not even one when they give up
        if isinstance(error, BROKEN) or type(error) is Exception or type(error).__name__ == "PanicException":
            raise SourceError(f"{name}: it cannot be read ({type(error).__name__})") from None
        raise


def table(file: Path, columns: Mapping[str, pl.DataType], name: str = "") -> pl.LazyFrame:
    """The rows of a parquet that has at least those columns, with those types. The others are not read."""
    name = name or file.name
    found = pl.read_parquet_schema(file)
    if wrong := sorted(column for column, kind in columns.items() if found.get(column) != kind):
        raise SourceError(f"{name}: it is not the expected table, look at {', '.join(wrong)}")
    pieces: Any = cast("Any", parquet).read_metadata(file)
    for group in range(pieces.num_row_groups):
        piece = pieces.row_group(group)
        values = max(piece.column(number).num_values for number in range(piece.num_columns))
        if (
            max(8 * values, piece.total_byte_size) > LARGEST
        ):  # a few bytes can say that a number repeats a billion times
            raise SourceError(f"{name}: it asks for more memory than any file of this source needs")
    return pl.scan_parquet(file).select(*columns)


class Capped(io.RawIOBase):
    """What comes out of a zip, counted while it is read: the size that the zip declares may be a lie."""

    def __init__(self, content: IO[bytes], largest: int, where: str) -> None:
        self.content, self.left, self.largest, self.where = content, largest, largest, where

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:  # its base promises less than what the interpreter gives
        data = self.content.read(len(buffer))
        self.left -= len(data)
        if self.left < 0:
            raise SourceError(f"{self.where} takes more than the {self.largest} bytes expected")
        buffer[: len(data)] = data
        return len(data)


@contextmanager
def member(file: Path, name: str, largest: int = LARGEST) -> Generator[IO[bytes]]:
    """One file of a zip, read where it is: nothing reaches the disk, and even less under a name that the zip brings."""
    with ZipFile(file) as archive:
        found = [entry for entry in archive.infolist() if entry.filename == name]
        if len(found) != 1:
            raise SourceError(f"{file.name}: it should have one {name} inside, and it has {len(found)}")
        with archive.open(found[0]) as content:
            yield io.BufferedReader(Capped(content, largest, f"{file.name}: {name}"), 2**20)


def measured(file: Path, largest: int = LARGEST) -> Path:
    """The same zip, or book of Excel, once everything inside has been counted: its reader opens it by itself."""
    with ZipFile(file) as archive:
        left = largest
        for entry in archive.infolist():
            with archive.open(entry) as content:
                counted = io.BufferedReader(Capped(content, left, f"{file.name}: what it has inside"), 2**20)
                while chunk := counted.read(2**20):
                    left -= len(chunk)
    return file
