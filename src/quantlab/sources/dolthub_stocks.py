"""Daily prices, payments and splits of every stock and fund listed in the United States, from 2011 to today.

Prices are the ones of each day. Before 2018 it only has who was still listed when somebody loaded the table, so until
27 March 2018 it only speaks of funds. Its splits and payments are incomplete, and neither is believed without looking
at the price.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import polars as pl

from quantlab import sessions
from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table
from quantlab.store import foreign
from quantlab.store.shape import at_close, slices, typed

NAME: Final = "dolthub_stocks"
COMMIT: Final = "6stha3m82670t8k9rgu5uovt06vc36gc"
EXPORT: Final = f"https://www.dolthub.com/csv/post-no-preference/stocks/{COMMIT}"
PRICES: Final = ("open", "high", "low", "close")


@dataclass(frozen=True, slots=True)
class Layout:
    columns: Mapping[str, pl.DataType]
    limits: foreign.Limits


LAYOUTS: Final = {
    "ohlcv.csv": Layout(
        {
            "date": pl.Date(),
            "act_symbol": pl.String(),
            **dict.fromkeys((*PRICES, "volume"), pl.Float64()),
        },
        {"date": foreign.DAYS, **dict.fromkeys(PRICES, foreign.DOLLARS), "volume": foreign.SHARES},
    ),
    "split.csv": Layout(
        {"act_symbol": pl.String(), "ex_date": pl.Date(), "to_factor": pl.Float64(), "for_factor": pl.Float64()},
        {"ex_date": foreign.DAYS, "to_factor": (0.0, 1e5), "for_factor": (0.0, 1e5)},
    ),
    "dividend.csv": Layout(
        {"act_symbol": pl.String(), "ex_date": pl.Date(), "amount": pl.Float64()},
        {"ex_date": foreign.DAYS, "amount": foreign.DOLLARS},
    ),
}


def reduce(original: Path, smaller: Path) -> None:
    """The same rows, checked and in Parquet. Which of the three files it is, its first line says."""
    with original.open("rb") as content:
        first = content.readline(foreign.BLOCK).decode(errors="replace").strip()
        content.seek(0)
        for name, layout in LAYOUTS.items():
            if first == ",".join(layout.columns):
                rows = foreign.table(name, content, tuple(layout.columns), layout.columns, layout.limits)
                return foreign.to_parquet(rows, smaller)
    raise foreign.ForeignFileError(f"{NAME}: none of its files starts with {first[:300]!r}")


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    """Its actions have the symbol where the final table has the asset, and nobody has confirmed them yet."""
    for rows in slices(folder / "ohlcv.csv", list(LAYOUTS["ohlcv.csv"].columns), sessions.FIRST, "date"):
        named = rows.rename({"act_symbol": "symbol", "date": "session"})
        yield Table.SYMBOL_BAR, typed(Table.SYMBOL_BAR, at_close(named, "session", NAME, COMMIT))
    told = (pl.col("for_factor") > 0) & (pl.col("to_factor") > 0)  # a few lines only say that something happened
    split = pl.scan_parquet(folder / "split.csv").with_columns(
        kind=pl.lit("split"),
        factor=pl.when(told).then(pl.col("for_factor") / pl.col("to_factor")).otherwise(float("nan")),
        cash=pl.lit(0.0),
    )
    paid = pl.scan_parquet(folder / "dividend.csv").with_columns(
        kind=pl.lit("dividend"), factor=pl.lit(1.0), cash=pl.col("amount")
    )
    names = pl.col("act_symbol").alias("asset_id"), "ex_date", "kind", "factor", "cash"
    actions = pl.concat([split.select(names), paid.select(names)]).filter(pl.col("ex_date") >= sessions.FIRST).collect()
    dated = at_close(actions.with_columns(confirmed=pl.lit(value=False)), "ex_date", NAME, COMMIT, estimated=True)
    yield Table.CORPORATE_ACTION, typed(Table.CORPORATE_ACTION, dated)


SPEC = SourceSpec(
    card=SourceCard(
        name="DoltHub post-no-preference/stocks",
        homepage="https://www.dolthub.com/repositories/post-no-preference/stocks",
        license="CC-BY-SA-4.0, as the licence inside it says; it does not say where its prices come from",
        redistributable=False,
        citation=f"post-no-preference, stocks, DoltHub, commit {COMMIT}",
        files=(
            RawFile(
                name="ohlcv.csv",
                url=f"{EXPORT}/ohlcv",
                sha256="97835e2c1f884a28323e54e03f8ed580bcf0280e664fab4291f8b77f1c883258",
            ),
            RawFile(
                name="split.csv",
                url=f"{EXPORT}/split",
                sha256="0a06ddd756ebfecb0867834a7300a74b6801054700acce0b9af702ee5c725c06",
            ),
            RawFile(
                name="dividend.csv",
                url=f"{EXPORT}/dividend",
                sha256="88e7c5395b4e97c429463636b4c42b6cf7ce818c227ea7a6f0a4d80757d9c396",
            ),
        ),
    ),
    normalize=normalize,
    reduce=reduce,
)
