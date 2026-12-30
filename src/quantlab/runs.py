"""Runs on disk. A folder appears complete or does not appear, and nobody changes it afterwards.

20261229T101500Z-9f3a1c2e/          run.json, forecasts.parquet, curves.parquet and model/
.partial/9f3a1c2e/block-0003.npz    what a run without an end has predicted so far
"""

import json
import re
import shutil
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from quantlab import files
from quantlab.contracts.forecasts import ALPHAS, FIELDS, LEVELS, Forecast
from quantlab.contracts.models import FitReport
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.runs import Artifact, RunRecord, SpanName
from quantlab.contracts.tables import Table
from quantlab.errors import UnknownNameError, UserError

NAME = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}")
SEVERAL = {"quantiles": ("quantile", LEVELS), "shortfall": ("shortfall", ALPHAS)}  # field -> name and level of a column


class AlteredRunError(UserError, ValueError):
    """Somebody changed, added or lost a file of a run after it was published."""


@dataclass(frozen=True, slots=True)
class StoredBlock:
    """What one block of a walk leaves for whoever goes on with it."""

    forecast: Forecast
    report: FitReport
    seconds: float


class Unfinished:
    """The blocks of a run that has no end yet."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def blocks(self, key: Mapping[str, object]) -> list[StoredBlock]:
        """The ones made with this same `key`: tables, code… Any other is thrown away, or two runs would mix."""
        note, wanted = self.folder / "key.json", json.dumps(key, sort_keys=True)
        if not note.exists() or note.read_text(encoding="utf-8") != wanted:
            _forget(self.folder)
            self.folder.mkdir(parents=True)
            note.write_text(wanted, encoding="utf-8")
        return [_read_block(file) for file in self._files()]

    def add(self, block: StoredBlock) -> None:
        place = self.folder / f"block-{len(self._files()):04d}.npz"
        written = place.with_name(f"{place.name}.new")
        given = {name: values for name in FIELDS if (values := getattr(block.forecast, name)) is not None}
        report = {field.name: getattr(block.report, field.name) for field in fields(FitReport)}
        with written.open("wb") as file:
            np.savez(
                file,
                allow_pickle=False,
                origins=block.forecast.origins,
                horizons=np.asarray(block.forecast.horizons),
                cleanliness=block.forecast.cleanliness,
                report=np.asarray(json.dumps(report)),
                seconds=np.asarray(block.seconds),
                **given,
            )
        files.appear(written, place)

    def _files(self) -> list[Path]:
        return sorted(self.folder.glob("block-*.npz"))


class RunStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def records(self, experiment: str | None = None, span: SpanName | None = None) -> Iterator[RunRecord]:
        """Newest first, failed ones included."""
        for record in self._read("*"):
            if experiment in {None, record.experiment} and span in {None, record.span}:
                yield record

    def record(self, run: str) -> RunRecord:
        return RunRecord.model_validate_json((self._place(run) / "run.json").read_text(encoding="utf-8"))

    def finished(self, fingerprint: str, versions: Mapping[Table, str], inputs: Sequence[str]) -> RunRecord | None:
        """A run with those settings that read the same tables and the same runs: there is no need to repeat it."""
        now = {str(table): version for table, version in versions.items()}
        for record in self._read(f"*-{fingerprint[:8]}"):
            same = record.fingerprint == fingerprint and record.inputs == tuple(inputs)
            if same and record.state == "finished" and record.tables.items() <= now.items():
                return record
        return None

    def forecast(self, run: str, panel: Panel) -> Forecast:
        """What the run said, on the rows and columns of `panel`; NaN for the assets that it did not have."""
        folder = self._place(run)
        return _forecast(pl.read_parquet(_untouched(folder, self.record(run), "forecasts.parquet")), panel)

    def curves(self, run: str) -> pl.DataFrame:
        """Columns `fit`, `name`, `step` and `value`."""
        folder = self._place(run)
        return pl.read_parquet(_untouched(folder, self.record(run), "curves.parquet"))

    def model(self, run: str) -> Path:
        """Folder with its last fit, checked against the digests of the record."""
        folder, record = self._place(run), self.record(run)
        if not (folder / "model").is_dir():
            raise UnknownNameError(f"{run} did not keep its model")
        there = {path.relative_to(folder).as_posix() for path in (folder / "model").rglob("*") if not path.is_dir()}
        for name in sorted(there | {a.path for a in record.artifacts if a.path.startswith("model/")}):
            _untouched(folder, record, name)
        return folder / "model"

    def start(self, fingerprint: str) -> tuple[str, datetime]:
        """Name and moment of a run that begins now. It waits for the next second if this one is taken."""
        while True:
            now = datetime.now(UTC)
            name = f"{now:%Y%m%dT%H%M%SZ}-{fingerprint[:8]}"
            if not (self.folder / name).exists():
                return name, now.replace(microsecond=0)
            time.sleep(1 - now.microsecond / 1e6)

    def publish(
        self,
        record: RunRecord,
        panel: Panel | None,
        forecast: Forecast | None,
        fits: Sequence[FitReport],
        save: Callable[[Path], None] | None = None,
    ) -> RunRecord:
        """Write everything next to its place and rename. The record returns with its list of files."""
        pending = self._pending(record.fingerprint)
        written = pending / record.id
        shutil.rmtree(written, ignore_errors=True)
        written.mkdir(parents=True)
        if forecast is not None:
            if panel is None:
                raise ValueError("a forecast needs its panel to say of which day and asset it speaks")
            _frame(forecast, panel).write_parquet(written / "forecasts.parquet")
        _curves(fits).write_parquet(written / "curves.parquet")
        if save is not None:
            (written / "model").mkdir()
            save(written / "model")
        artifacts = tuple(
            Artifact(path=file.relative_to(written).as_posix(), sha256=files.sha256(file), bytes=file.stat().st_size)
            for file in sorted(written.rglob("*"))
            if file.is_file()
        )
        record = record.model_copy(update={"artifacts": artifacts})
        (written / "run.json").write_text(record.model_dump_json(indent=1), encoding="utf-8")
        files.appear(written, self.folder / record.id)
        if record.state == "finished":
            _forget(pending)
        else:
            with suppress(OSError):  # its blocks stay, for whoever repeats the order
                pending.rmdir()
        return record

    @contextmanager
    def unfinished(self, fingerprint: str) -> Generator[Unfinished]:
        """The blocks of these settings, for one process at a time: a second one waits, and finds the work done."""
        pending = self._pending(fingerprint)
        with files.alone(pending.with_name(f"{pending.name}.lock")):
            yield Unfinished(pending)

    def _pending(self, fingerprint: str) -> Path:
        return self.folder / ".partial" / fingerprint[:8]

    def _place(self, run: str) -> Path:
        if not NAME.fullmatch(run) or not (self.folder / run).is_dir():
            raise UnknownNameError(f"there is no run called '{run}'")
        return self.folder / run

    def _read(self, pattern: str) -> Iterator[RunRecord]:
        for folder in sorted(self.folder.glob(pattern), reverse=True):
            if NAME.fullmatch(folder.name):
                yield self.record(folder.name)


def _forget(blocks: Path) -> None:
    """Delete the blocks of a run. Their key goes first: if this is cut too, nobody goes on from the ones left."""
    (blocks / "key.json").unlink(missing_ok=True)
    shutil.rmtree(blocks, ignore_errors=True)


def _untouched(folder: Path, record: RunRecord, name: str) -> Path:
    digests = {artifact.path: artifact.sha256 for artifact in record.artifacts}
    file = folder / name
    if name not in digests or not file.is_file() or files.sha256(file) != digests[name]:
        raise AlteredRunError(f"{record.id}: {name} is not the file that the run wrote")
    return file


def _read_block(file: Path) -> StoredBlock:
    with np.load(file, allow_pickle=False) as arrays:
        report = json.loads(str(arrays["report"]))
        return StoredBlock(
            Forecast(
                origins=arrays["origins"],
                horizons=tuple(arrays["horizons"].tolist()),
                cleanliness=arrays["cleanliness"],
                **{name: arrays[name] for name in FIELDS if name in arrays},
            ),
            FitReport(**report | {"curves": {name: tuple(values) for name, values in report["curves"].items()}}),
            float(arrays["seconds"]),
        )


def _curves(fits: Sequence[FitReport]) -> pl.DataFrame:
    rows = [
        (fit, name, step, value)
        for fit, report in enumerate(fits)
        for name, values in report.curves.items()
        for step, value in enumerate(values)
    ]
    schema = {"fit": pl.Int32, "name": pl.String, "step": pl.Int32, "value": pl.Float64}
    return pl.DataFrame(rows, schema=schema, orient="row")


def _frame(forecast: Forecast, panel: Panel) -> pl.DataFrame:
    """One row per origin, asset and horizon, in that order, and one column per quantity."""
    days, assets, horizons = len(forecast.origins), len(panel.assets), len(forecast.horizons)
    asset = pl.Series(np.tile(np.repeat(np.arange(assets, dtype=np.uint32), horizons), days))
    columns: dict[str, pl.Series] = {
        "session": pl.Series(np.repeat(panel.sessions[forecast.origins], assets * horizons)),
        "asset_id": asset.cat.to(pl.Enum(panel.assets)),
        "horizon": pl.Series(np.tile(np.asarray(forecast.horizons, np.int16), days * assets)),
        "cleanliness": pl.Series(np.repeat(forecast.cleanliness, assets * horizons)),
    }
    for field in FIELDS:
        values: Compact | None = getattr(forecast, field)
        if values is None:
            continue
        if field not in SEVERAL:
            columns[field] = pl.Series(values.reshape(-1))
            continue
        name, levels = SEVERAL[field]
        for k, level in enumerate(levels):
            columns[f"{name}_{level}"] = pl.Series(values[..., k].reshape(-1))
    return pl.DataFrame(columns)


def _forecast(stored: pl.DataFrame, panel: Panel) -> Forecast:
    """The inverse of `_frame`, whose order it trusts, moved to the rows and columns of another panel."""
    horizons: tuple[int, ...] = tuple(stored["horizon"].unique(maintain_order=True).to_list())
    assets: list[str] = stored["asset_id"].cast(pl.String).unique(maintain_order=True).to_list()
    shape = (-1, len(assets), len(horizons))
    days = stored["session"].gather_every(len(assets) * len(horizons)).to_numpy().astype("datetime64[D]")
    inside = np.isin(days, panel.sessions)
    if not inside.any():
        raise ValueError(f"no origin in this panel: the run goes from {days[0]} to {days[-1]}")
    where = {name: column for column, name in enumerate(assets)}
    here = [column for column, name in enumerate(panel.assets) if name in where]
    there = [where[panel.assets[column]] for column in here]

    def move(name: str) -> Compact:
        said = stored[name].to_numpy().reshape(shape)[inside]
        out = np.full((len(said), len(panel.assets), len(horizons)), np.nan, np.float32)
        out[:, here] = said[:, there]
        return out

    given: dict[str, Compact] = {}
    for field in FIELDS:
        name, levels = SEVERAL.get(field, (field, None))
        if levels is None and field in stored.columns:
            given[field] = move(field)
        elif levels is not None and f"{name}_{levels[0]}" in stored.columns:
            given[field] = np.stack([move(f"{name}_{level}") for level in levels], -1)
    return Forecast(
        origins=np.searchsorted(panel.sessions, days[inside]).astype(np.int64),
        horizons=horizons,
        cleanliness=stored["cleanliness"].gather_every(len(assets) * len(horizons)).to_numpy()[inside].astype(np.str_),
        **given,
    )
