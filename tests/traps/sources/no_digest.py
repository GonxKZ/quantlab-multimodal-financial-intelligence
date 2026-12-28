"""Trap: a source with a file that nobody could tell apart from another one."""

from pathlib import Path

import polars as pl

from quantlab.contracts.components import RawFile, SourceCard, SourceSpec
from quantlab.contracts.tables import Table


def normalize(folder: Path) -> list[tuple[Table, pl.DataFrame]]:
    return []


SPEC = SourceSpec(
    card=SourceCard(
        name="no_digest",
        homepage="https://example.org",
        license="CC0-1.0",
        redistributable=True,
        citation="Nobody",
        files=(RawFile(name="prices.csv", url="https://example.org/prices.csv"),),
    ),
    normalize=normalize,
)
