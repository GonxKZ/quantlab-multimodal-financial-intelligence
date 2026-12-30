"""Daily prices of some three thousand American companies up to 27 March 2018, the day when Quandl stopped its table.

They are the ones of each day, not adjusted, and the payments and splits come in the same rows. It keeps companies that
later disappeared, which is why it rules while it lasts.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Final

import polars as pl

from quantlab import sessions
from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table
from quantlab.store import foreign
from quantlab.store.shape import at_close, slices, typed

NAME: Final = "wiki_prices"
VERSION: Final = "1"  # of the copy in Kaggle
ARCHIVE: Final = "WIKI_PRICES.csv.zip"
INSIDE: Final = "WIKI_PRICES.csv"
SIZE: Final = 2**31  # bytes; it takes 1.8 thousand millions
PRICES: Final = ("open", "high", "low", "close")
HEADER: Final = (
    *("ticker", "date", *PRICES, "volume", "ex-dividend", "split_ratio"),
    *("adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"),
)
COLUMNS: Final[dict[str, pl.DataType]] = {
    "ticker": pl.String(),
    "date": pl.Date(),
    **dict.fromkeys((*PRICES, "volume", "ex-dividend", "split_ratio"), pl.Float64()),
}
LIMITS: Final[foreign.Limits] = {
    "date": foreign.DAYS,
    **dict.fromkeys(PRICES, foreign.DOLLARS),
    "volume": foreign.SHARES,
    "ex-dividend": foreign.DOLLARS,
    "split_ratio": (1e-5, 1e5),
}


def reduce(archive: Path, smaller: Path) -> None:
    """The adjusted columns stay out: they change with each later split, and nobody should read them."""
    with foreign.member(archive, INSIDE, SIZE) as content:
        foreign.to_parquet(foreign.table(f"{ARCHIVE}: {INSIDE}", content, HEADER, COLUMNS, LIMITS), smaller)


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    """Prices, and next to them payments and splits. Its actions have the symbol where the final table has the asset."""
    for rows in slices(folder / ARCHIVE, list(COLUMNS), sessions.FIRST, "date"):
        named = at_close(rows.rename({"ticker": "symbol", "date": "session"}), "session", NAME, VERSION)
        yield Table.SYMBOL_BAR, typed(Table.SYMBOL_BAR, named)
        for kind, happened, factor, cash in (
            ("dividend", pl.col("ex-dividend") > 0, pl.lit(1.0), pl.col("ex-dividend")),
            ("split", pl.col("split_ratio") != 1, 1 / pl.col("split_ratio"), pl.lit(0.0)),
        ):
            actions = named.filter(happened).with_columns(
                asset_id="symbol",
                ex_date="session",
                kind=pl.lit(kind),
                factor=factor,
                cash=cash,
                confirmed=pl.lit(value=False),
            )
            yield Table.CORPORATE_ACTION, typed(Table.CORPORATE_ACTION, actions)


SPEC = SourceSpec(
    card=SourceCard(
        name="Quandl WIKI Prices",
        homepage="https://www.kaggle.com/datasets/marketneutral/quandl-wiki-prices-us-equites",
        license="Unknown: who uploaded the copy says that it was in the public domain",
        redistributable=False,
        citation="Quandl, WIKI Prices, end of day stock prices curated by its community, last update of 27 March 2018",
        files=(
            RawFile(
                name=ARCHIVE,
                url="https://www.kaggle.com/api/v1/datasets/download/marketneutral/quandl-wiki-prices-us-equites/WIKI_PRICES.csv",
                sha256="36c667bbecf42c43e5b9e8e4e5d9a1268522705bc40a4bac9671d62c1a20cbae",
            ),
        ),
    ),
    normalize=normalize,
    reduce=reduce,
)
