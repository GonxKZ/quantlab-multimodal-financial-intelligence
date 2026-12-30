"""One version of the real tables, from the files that `quantlab data build` leaves."""

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import polars as pl

from quantlab.contracts.components import ReaderSpec
from quantlab.contracts.tables import Table, TableReader, visible
from quantlab.errors import ConfigError, UnknownNameError
from quantlab.store.versions import Store

UNSET = "unset"  # what a protocol says before its first build
LATEST = "latest"  # for the service: the last version that was made here, whatever its name


class StoredTables:
    def __init__(self, store: Store, version: str) -> None:
        self._store, self._version = store, version
        self._manifests = store.manifests(version)

    @property
    def version(self) -> str:
        return self._version

    @property
    def versions(self) -> Mapping[Table, str]:
        return {table: manifest.version for table, manifest in self._manifests.items()}

    def scan(self, table: Table, known_by: datetime) -> pl.LazyFrame:
        if table not in self._manifests:
            there = ", ".join(self._manifests)
            raise UnknownNameError(f"version {self._version} of the data has no {table}; it has: {there}")
        return visible(table, self._store.rows(self._manifests[table]), known_by)


def open_store(version: str, folder: Path) -> TableReader:
    store = Store(folder)
    made = store.releases() if version in {UNSET, LATEST} else (version,)
    if version == UNSET:
        there = f"; these are in {folder}: {', '.join(made)}" if made else ""
        raise ConfigError(f"the protocol does not say which data to use: `quantlab data build` makes them{there}")
    if not made:
        raise UnknownNameError(f"there is no version of the data in {folder}: `quantlab data build` makes the first")
    return StoredTables(store, made[-1])


SPEC = ReaderSpec(open_store)
