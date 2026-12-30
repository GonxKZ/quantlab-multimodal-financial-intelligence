"""The digest of some rows: the same for the same data, whoever wrote them, and another one for any change."""

from datetime import UTC, date, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quantlab.store.content import content

arrow: Any = import_module("pyarrow")  # which says nothing of its types
parquet: Any = import_module("pyarrow.parquet")
SCHEMA: dict[str, pl.DataType] = {
    "asset_id": pl.String(),
    "session": pl.Date(),
    "available_at": pl.Datetime("us", "UTC"),
    "price": pl.Float64(),
    "rank": pl.Int16(),
    "confirmed": pl.Boolean(),
    "vector": pl.List(pl.Float32),
}
KEY = ("asset_id", "session")


def rows(**changes: Any) -> pl.DataFrame:
    columns: dict[str, Any] = {
        "asset_id": ["A@2010-01-04", "B@2010-01-04", "B@2010-01-04"],
        "session": [date(2015, 1, 2), date(2015, 1, 2), date(2015, 1, 5)],
        "available_at": [datetime(2015, 1, 2, 21, tzinfo=UTC)] * 2 + [None],
        "price": [1.5, None, 2.0],
        "rank": [1, 2, None],
        "confirmed": [True, False, None],
        "vector": [[1.0, 2.0], [], None],
    }
    return pl.DataFrame(columns | changes, schema=SCHEMA)


BASE = content(rows(), KEY)


def test_the_order_of_rows_and_columns_does_not_count() -> None:
    assert content(rows().reverse(), KEY) == BASE
    assert content(rows().select(sorted(SCHEMA, reverse=True)), KEY) == BASE


def test_who_wrote_the_file_does_not_count(tmp_path: Path) -> None:
    rows().write_parquet(tmp_path / "polars.parquet")
    parquet.write_table(arrow.table(rows()), tmp_path / "arrow.parquet")
    assert (tmp_path / "polars.parquet").read_bytes() != (tmp_path / "arrow.parquet").read_bytes()
    for name in ("polars", "arrow"):
        assert content(pl.read_parquet(tmp_path / f"{name}.parquet"), KEY) == BASE


@pytest.mark.parametrize(
    "change",
    [
        {"asset_id": ["A@2010-01-04", "B@2010-01-04", "B@2010-01-05"]},
        {"session": [date(2015, 1, 2), date(2015, 1, 2), date(2015, 1, 6)]},
        {"price": [1.5, None, np.nextafter(2.0, 3.0)]},
        {"price": [1.5, 0.0, 2.0]},  # a missing number is not a zero
        {"price": [1.5, float("nan"), 2.0]},  # nor a number that nobody can say
        {"rank": [1, 2, 0]},
        {"confirmed": [True, None, None]},
        {"vector": [[1.0], [2.0], None]},  # the same numbers, cut in another place
        {"vector": [[1.0, 2.0], None, None]},
    ],
    ids=lambda change: next(iter(change)),
)
def test_any_other_value_counts(change: dict[str, Any]) -> None:
    assert content(rows(**change), KEY) != BASE


def test_a_type_and_a_name_count() -> None:
    assert content(rows().with_columns(pl.col("rank").cast(pl.Int32)), KEY) != BASE
    assert content(rows().rename({"rank": "place"}), KEY) != BASE
    assert content(rows().drop("rank"), KEY) != BASE


def test_two_ways_of_writing_one_number_are_the_same() -> None:
    other_nan = np.frombuffer(np.uint64(0x7FF8_0000_0000_0001).tobytes())[0]
    assert content(rows(price=[0.0, float("nan"), 2.0]), KEY) == content(rows(price=[-0.0, other_nan, 2.0]), KEY)


def test_a_type_that_no_table_has_is_refused() -> None:
    with pytest.raises(TypeError, match="Categorical"):
        content(rows().with_columns(pl.col("asset_id").cast(pl.Categorical)), KEY)


@settings(deadline=None)  # a busy machine is not a wrong digest
@given(st.lists(st.text(), min_size=1, max_size=5), st.lists(st.text(), min_size=1, max_size=5))
def test_texts_are_told_apart_wherever_they_are_cut(one: list[str], two: list[str]) -> None:
    def named(texts: list[str]) -> str:
        return content(pl.DataFrame({"n": range(len(texts)), "text": texts}), ("n",))

    assert (named(one) == named(two)) == (one == two)
