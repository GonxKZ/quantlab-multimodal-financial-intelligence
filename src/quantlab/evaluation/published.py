"""The folder of one study under `results/`: what the evaluator leaves there and everybody else reads.

    study.json           methods, runs, commit, versions, machine and time
    days.csv             the sessions that are scored, how many assets each one has and the state of the market
    daily/<method>.csv   mean loss of each session, enough to repeat every contrast without data
    rows.csv             rows without a number, and because of which method
    scores.csv …         the summaries

Contrasts are always worked out from these files and never from what is in memory, so whoever reads them gets the
same figures to the last digit.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import polars as pl
import polars.selectors as cs
from pydantic import JsonValue, ValidationError

from quantlab.contracts.models import Strict
from quantlab.contracts.runs import Hardware, Method, SpanName, Study
from quantlab.errors import ConfigError, UnknownNameError, UserError
from quantlab.evaluation.scoring import Scores

LARGEST = 2**20  # bytes: the repository takes no file above it
DIGITS = 8  # significant ones


class Ran(Strict):
    """One run behind the figures. Its record and its forecasts stay out of Git."""

    id: str
    experiment: str
    span: SpanName
    seed: int
    seconds: float
    parameters: int
    commit: str | None
    clean_tree: bool
    other_code: bool  # the modules that made it have changed since then


class Made(Strict):
    """`study.json`: with what the tables next to it were made."""

    schema_version: Literal[1] = 1
    study: Study
    methods: tuple[Method, ...]
    families: dict[str, tuple[str, ...]]  # method -> families of the models that it has
    cleanliness: dict[str, dict[str, int]]  # method -> level -> scored sessions
    experiments: dict[str, JsonValue]  # settings, by id
    runs: tuple[Ran, ...]
    command: tuple[str, ...]
    commit: str | None
    clean_tree: bool
    written_at: datetime
    seconds: float
    data_version: str
    truth: str  # digest of the prices, dividends, names and universe that gave the outcomes
    protocol_sha256: str
    permit_sha256: str | None
    hardware: Hardware


@dataclass(frozen=True, slots=True)
class Published:
    folder: Path

    @property
    def made(self) -> Made:
        file = self.folder / "study.json"
        if not file.is_file():
            raise UnknownNameError(f"there is no study in {self.folder}: quantlab evaluate leaves it there")
        try:
            return Made.model_validate_json(file.read_text(encoding="utf-8"))
        except ValidationError as error:
            raise ConfigError(f"{file}: {error}") from error

    def has(self, name: str) -> bool:
        return self._file(name).is_file()

    def daily(self, method: str) -> pl.DataFrame:
        """One line per scored session and one column per loss and horizon, as `qlike_5`."""
        return self.table(f"daily/{method}")

    def table(self, name: str) -> pl.DataFrame:
        if not self.has(name):
            there = sorted(file.relative_to(self.folder).as_posix()[:-4] for file in self.folder.rglob("*.csv"))
            raise UnknownNameError(f"there is no '{name}' in {self.folder}; there are: {', '.join(there) or 'none'}")
        return pl.read_csv(self._file(name), try_parse_dates=True, infer_schema_length=None)

    def _file(self, name: str) -> Path:
        return self.folder / f"{name}.csv"  # not `with_suffix`: names of methods have dots

    def write(self, made: Made, scores: Scores) -> None:
        """All of it or nothing. What an earlier evaluation left here goes away, and Git remembers it."""
        self.folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.folder.parent, prefix=".") as place:
            new = Published(Path(place, "new"))
            (new.folder / "daily").mkdir(parents=True)
            (new.folder / "study.json").write_text(made.model_dump_json(indent=1) + "\n", encoding="utf-8")
            new.add("days", scores.days)
            for method, losses in scores.daily.items():
                new.add(f"daily/{method}", losses)
            new.add_all(scores.tables)
            if self.folder.exists():
                self.folder.rename(Path(place, "old"))
            new.folder.rename(self.folder)

    def add_all(self, tables: Mapping[str, pl.DataFrame]) -> None:
        for name, table in tables.items():
            if len(table):
                self.add(name, table)

    def add(self, name: str, table: pl.DataFrame) -> None:
        save(self._file(name), table)


def save(file: Path, table: pl.DataFrame) -> None:
    """A table for people and for Git: few digits, and never larger than what the repository takes."""
    text = table.with_columns(cs.float().round_sig_figs(DIGITS)).write_csv().encode()
    if len(text) > LARGEST:
        raise UserError(f"{file} would have {len(text)} bytes, and the repository takes {LARGEST}: divide the study")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(text)


def studies(results: Path) -> list[Published]:
    """Every study that was scored, by its place: `validation/<study>` and `test/<study>`."""
    return [Published(file.parent) for file in sorted(results.glob("*/*/study.json"))]


def place(results: Path, study: Study) -> Published:
    return Published(results / ("test" if study.window in {"1", "2"} else "validation") / study.id)
