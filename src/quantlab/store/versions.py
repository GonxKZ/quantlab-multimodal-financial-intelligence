"""What the data folder keeps: files named by their digest, and the versions that say which ones go together.

objects/ab/abcdef….parquet          one year of one table; its name is its sha256
manifests/<table>/<version>.json    its years, and from which files, function and commit each one came
releases/<version>.json             which version of each table goes with which

A version is named after the values of its rows, so the same data have the same name whoever builds them and whenever.
Nothing is changed once written. A release is the last thing to appear: a build that is cut leaves none.
"""

import hashlib
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal, Self

import polars as pl
from pydantic import ValidationError

from quantlab import files, provenance
from quantlab.contracts.components import SourceCard
from quantlab.contracts.models import Strict
from quantlab.contracts.tables import OUTCOMES, TABLES, Table, check, truth
from quantlab.download import MANIFEST, Fetched
from quantlab.download import Manifest as Raw
from quantlab.errors import UnknownNameError, UserError
from quantlab.store.content import content

SHORT = 16  # digits of the name of a release, which people type


class AlteredDataError(UserError, ValueError):
    """Somebody changed, cut or deleted a file of the store after it was written."""


class Step(Strict):
    """The code that made some rows."""

    function: str
    code: str  # digest of its module and of all that it imports
    commit: str | None  # None outside a repository
    clean_tree: bool

    @classmethod
    def of(cls, *functions: Callable[..., object]) -> Self:
        place = provenance.checkout()
        return cls(
            function=", ".join(f"{function.__module__}.{function.__qualname__}" for function in functions),
            code=provenance.code(*sorted({function.__module__ for function in functions})),
            commit=place.commit,
            clean_tree=place.clean,
        )


class Origin(Strict):
    """One version of a source: what was downloaded, and what its licence allows."""

    source: str
    version: str  # raw/<source>/<version>
    license: str
    redistributable: bool
    files: dict[str, Fetched]

    @classmethod
    def of(cls, card: SourceCard, folder: Path) -> Self:
        raw = Raw.model_validate_json((folder / MANIFEST).read_text(encoding="utf-8"))
        return cls(
            source=raw.source,
            version=folder.name,
            license=card.license,
            redistributable=card.redistributable,
            files=raw.files,
        )


class Partition(Strict):
    year: int
    object: str  # sha256 of its file
    content: str  # digest of its rows
    rows: int
    bytes: int
    first: date  # of the column that names the year
    last: date
    known: datetime | None  # when its last row became available; None in a table without times
    step: Step
    origins: tuple[str, ...]  # <source>/<version>, explained in the manifest


class Manifest(Strict):
    schema_version: Literal[1] = 1
    table: Table
    partitions: tuple[Partition, ...]
    origins: dict[str, Origin]

    @property
    def version(self) -> str:
        return _digest(self.table, *(f"{part.year} {part.content}" for part in self.partitions))


class Release(Strict):
    schema_version: Literal[1] = 1
    tables: dict[Table, str]
    truth: str | None  # None while it lacks a table that decides outcomes
    made_at: datetime
    commit: str | None

    @property
    def version(self) -> str:
        return _digest(*(f"{table} {self.tables[table]}" for table in sorted(self.tables)))[:SHORT]


class Store:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def write(self, table: Table, frames: Iterable[pl.DataFrame], step: Step, origins: Mapping[str, Origin]) -> str:
        """Keep a table and return its version. Only the years that are new reach the disk.

        A frame has whole years. Each year names the sources in its rows, or all of `origins` if the rows do not say.
        """
        known, there = self._known(table), dict[str, Origin]()
        found: dict[int, Partition] = {}
        for frame in frames:
            for year, rows in by_year(table, frame):
                if year in found:
                    raise ValueError(f"{table}: {year} comes in two pieces")
                digest = content(check(table, rows), TABLES[table].key)
                if digest in known:
                    found[year], its = known[digest]
                else:
                    its = {f"{o.source}/{o.version}": o for o in _sources(rows, origins)}
                    found[year] = self._keep(table, year, rows, digest, step, tuple(sorted(its)))
                there |= its
        manifest = Manifest(table=table, partitions=tuple(found[year] for year in sorted(found)), origins=there)
        self._appear(self._manifest(table, manifest.version), manifest)
        return manifest.version

    def publish(self, tables: Mapping[Table, str]) -> str:
        """Name a set of tables that go together. To add one to a release: `publish(release.tables | {table: …})`."""
        for table, version in tables.items():
            self._verified(self.manifest(table, version))
        release = Release(
            tables={table: tables[table] for table in sorted(tables)},
            truth=truth(tables) if set(OUTCOMES) <= set(tables) else None,
            made_at=datetime.now(UTC),
            commit=provenance.checkout().commit,
        )
        self._appear(self._release(release.version), release)
        return release.version

    def releases(self) -> tuple[str, ...]:
        """Oldest first."""
        names = [file.stem for file in (self.folder / "releases").glob("*.json")]
        return tuple(sorted(names, key=lambda name: (self.release(name).made_at, name)))

    def release(self, version: str) -> Release:
        file = self._release(version)
        if not file.is_file():
            there = ", ".join(sorted(found.stem for found in file.parent.glob("*.json"))) or "none yet"
            raise UnknownNameError(f"there is no version '{version}' of the data in {self.folder}; there are: {there}")
        return _read(file, Release)

    def manifest(self, table: Table, version: str) -> Manifest:
        file = self._manifest(table, version)
        if not file.is_file():
            raise AlteredDataError(f"{file} is missing")
        return _read(file, Manifest)

    def manifests(self, version: str) -> dict[Table, Manifest]:
        """Every table of a release, once its files are known to be there."""
        return {table: self._verified(self.manifest(table, v)) for table, v in self.release(version).tables.items()}

    def paths(self, manifest: Manifest) -> list[Path]:
        return [self._object(partition.object) for partition in manifest.partitions]

    def rows(self, manifest: Manifest) -> pl.LazyFrame:
        """All of them. Whoever wants to know what could be seen at some moment asks a reader."""
        paths = self.paths(manifest)
        return pl.scan_parquet(paths) if paths else pl.LazyFrame(schema=TABLES[manifest.table].schema())

    def _known(self, table: Table) -> dict[str, tuple[Partition, dict[str, Origin]]]:
        """Years that some version of the table already has, by the digest of their rows."""
        found: dict[str, tuple[Partition, dict[str, Origin]]] = {}
        for file in sorted((self.folder / "manifests" / table).glob("*.json")):
            manifest = _read(file, Manifest)
            for part in manifest.partitions:
                if part.content not in found and self._whole(part):
                    found[part.content] = part, {name: manifest.origins[name] for name in part.origins}
        return found

    def _keep(
        self, table: Table, year: int, rows: pl.DataFrame, digest: str, step: Step, origins: tuple[str, ...]
    ) -> Partition:
        spec = TABLES[table]
        ordered = rows.sort(spec.key)
        partial = self.folder / "objects/.partial"
        with files.alone(self.folder / "objects/.lock"):  # so what is in `partial` was left by somebody who was cut
            shutil.rmtree(partial, ignore_errors=True)
            partial.mkdir(parents=True)
            written = partial / f"{table}-{year}.parquet"
            ordered.write_parquet(written)
            name, size = files.sha256(written), written.stat().st_size
            _appear(written, self._object(name))
        days = ordered[spec.year_of].cast(pl.Date)
        return Partition(
            year=year,
            object=name,
            content=digest,
            rows=len(ordered),
            bytes=size,
            first=days.min(),  # pyright: ignore[reportArgumentType] - a column of dates that is not empty
            last=days.max(),  # pyright: ignore[reportArgumentType]
            known=ordered["available_at"].max() if spec.timed else None,  # pyright: ignore[reportArgumentType]
            step=step,
            origins=origins,
        )

    def _whole(self, part: Partition) -> bool:
        place = self._object(part.object)
        return place.is_file() and place.stat().st_size == part.bytes

    def _verified(self, manifest: Manifest) -> Manifest:
        """Its files are there with their size. Their digest takes longer, and `quantlab data check` looks at it."""
        for part in manifest.partitions:
            if not self._whole(part):
                raise AlteredDataError(f"{manifest.table} of {part.year}: {self._object(part.object)} is not whole")
        return manifest

    def _appear(self, place: Path, document: Manifest | Release) -> None:
        """If it is there, it says the same rows, and who made them first stays written."""
        written = place.with_name(f"{place.name}.new")
        with files.alone(place.parent / ".lock"):
            written.write_text(document.model_dump_json(indent=1), encoding="utf-8")
            _appear(written, place)

    def _object(self, name: str) -> Path:
        return self.folder / "objects" / name[:2] / f"{name}.parquet"

    def _manifest(self, table: Table, version: str) -> Path:
        return self.folder / "manifests" / table / f"{version}.json"

    def _release(self, version: str) -> Path:
        return self.folder / "releases" / f"{version}.json"


def _appear(written: Path, place: Path) -> None:
    try:
        files.appear(written, place)
    except FileExistsError:
        written.unlink()


def _digest(*lines: str) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def by_year(table: Table, frame: pl.DataFrame) -> Iterator[tuple[int, pl.DataFrame]]:
    column = TABLES[table].year_of
    if column not in frame.columns:
        check(table, frame)  # which says what is wrong with its columns
    year = frame[column].dt.year()
    if year.null_count():
        raise ValueError(f"{table}: {year.null_count()} rows have no '{column}', and it names the year of their file")
    for value in year.unique().sort():
        yield value, frame.filter(year == value)


def _sources(rows: pl.DataFrame, origins: Mapping[str, Origin]) -> list[Origin]:
    if "source" not in rows.columns:
        return list(origins.values())
    return [origins[name] for name in rows["source"].unique() if name in origins]


def _read[T: Manifest | Release](file: Path, kind: type[T]) -> T:
    """The name of a document is the digest of what it says, so a change in it is seen here."""
    try:
        document = kind.model_validate_json(file.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise AlteredDataError(f"{file} is not a {kind.__name__.lower()}: {error}") from error
    if document.version != file.stem:
        raise AlteredDataError(f"{file} says something else than when it was written")
    return document
