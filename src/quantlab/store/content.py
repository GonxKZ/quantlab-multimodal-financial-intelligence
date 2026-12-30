"""Digest of the rows of a table, from their values alone.

A Parquet file has another digest as soon as another library, or another version of the same one, writes it. This one
only changes when some data do, so the name of a version comes from it.
"""

import hashlib
import json
from collections.abc import Iterator, Sequence
from typing import Final

import numpy as np
import polars as pl

_NUMBERS: Final[dict[pl.DataType, str]] = {
    pl.Boolean(): "u1",
    pl.Int16(): "<i2",
    pl.Int32(): "<i4",
    pl.Int64(): "<i8",
    pl.UInt16(): "<u2",
    pl.UInt32(): "<u4",
    pl.Float32(): "<f4",
    pl.Float64(): "<f8",
    pl.Date(): "<i4",
    pl.Datetime("us", "UTC"): "<i8",
}


def content(rows: pl.DataFrame, key: Sequence[str]) -> str:
    """`key` puts the rows in order, so it has to tell each one from the others."""
    ordered, whole = rows.sort(key), hashlib.sha256()
    for name in sorted(rows.columns):
        for part in _parts(name, ordered[name]):
            whole.update(part)
    return whole.hexdigest()


def _parts(name: str, values: pl.Series) -> Iterator[bytes]:
    """The lengths go before what they measure: two different columns cannot give the same bytes."""
    kind, empty = values.dtype, values.is_null()
    yield json.dumps([name, str(kind.base_type()), len(values)]).encode()
    yield np.packbits(empty.to_numpy()).tobytes()
    if isinstance(kind, pl.List):
        yield from _parts(f"{name} length", values.list.len().fill_null(0))
        yield from _parts(f"{name} inside", values.explode(empty_as_null=False, keep_nulls=False))
    elif isinstance(kind, pl.String):
        yield from _parts(f"{name} length", values.str.len_bytes().fill_null(0))
        yield values.fill_null("").str.join("").item().encode()
    elif kind in _NUMBERS:
        physical = values.to_physical()
        numbers = physical.fill_null(value=False) if kind == pl.Boolean else physical.fill_null(0)
        plain = numbers.to_numpy().astype(_NUMBERS[kind])
        if kind.is_float():
            plain[np.isnan(plain)] = np.nan  # there are many, and they all say the same
            plain[plain == 0] = 0  # and two zeros, one of them negative
        yield plain.tobytes()
    else:
        raise TypeError(f"'{name}' is a {kind}, and no table has that type")
