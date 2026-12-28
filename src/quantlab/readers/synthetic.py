"""The synthetic world as a reader. Its version is the seed."""

from datetime import date
from pathlib import Path

from quantlab.contracts.components import ReaderSpec
from quantlab.contracts.tables import TableReader
from quantlab.errors import ConfigError
from quantlab.synthetic import invent


def open_world(version: str, folder: Path) -> TableReader:
    if not version.isdecimal():
        raise ConfigError(f"'{version}' is not the seed of an invented market: a whole number")
    return invent(date(2010, 1, 4), date(2016, 12, 30), seed=int(version)).tables


SPEC = ReaderSpec(open_world)
