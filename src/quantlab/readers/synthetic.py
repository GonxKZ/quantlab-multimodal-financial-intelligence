"""The synthetic world as a reader. Its version is the seed."""

from datetime import date
from pathlib import Path

from quantlab.contracts.components import ReaderSpec
from quantlab.contracts.tables import TableReader
from quantlab.synthetic import invent


def open_world(version: str, folder: Path) -> TableReader:
    return invent(date(2010, 1, 4), date(2016, 12, 30), seed=int(version)).tables


SPEC = ReaderSpec(open_world)
