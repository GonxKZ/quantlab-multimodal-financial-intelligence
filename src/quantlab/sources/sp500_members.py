"""Who was in the S&P 500 on each day since 1996, with the symbol of that day.

It only measures how much of the market the price files cover. The universe does not come from here: an index is chosen
by a committee that also looks at the future of a company, and its list was put together afterwards.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Final

import polars as pl

from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table
from quantlab.store import foreign

COMMIT: Final = "6dbde3d1160add8a45ce407d226929854229f8c9"
COLUMNS: Final[dict[str, pl.DataType]] = {
    "ticker": pl.String(),
    "company": pl.String(),
    "start_date": pl.Date(),
    "end_date": pl.Date(),
}


def normalize(folder: Path) -> Iterator[tuple[Table, pl.DataFrame]]:
    """No table speaks of an index."""
    yield from ()


def intervals(folder: Path) -> pl.DataFrame:
    """One row for each stay: `ticker`, `company`, `start_date` and `end_date`, its first day out, if it has left."""
    limits = {"start_date": foreign.DAYS, "end_date": foreign.DAYS}
    with (folder / "intervals.csv").open("rb") as content:
        return pl.concat(foreign.table("intervals.csv", content, tuple(COLUMNS), COLUMNS, limits))


SPEC = SourceSpec(
    card=SourceCard(
        name="S&P 500 historical components",
        homepage="https://github.com/fja05680/sp500",
        license="MIT",
        redistributable=True,
        citation=f"Farrell J. Aultman, sp500, commit {COMMIT}",
        files=(
            RawFile(
                name="intervals.csv",
                url=f"https://raw.githubusercontent.com/fja05680/sp500/{COMMIT}/S%26P%20500%20Ticker%20Intervals.csv",
                sha256="d07aeb03c410cf039c2e08ed640a467bbb39488a0cc916a31b9865d3aa6f6aff",
            ),
        ),
    ),
    normalize=normalize,
)
