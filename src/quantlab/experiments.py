"""Run experiments and leave them on disk. What is already done is not repeated, and what was cut goes on."""

import json
import logging
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import get_args

import numpy as np
import polars as pl
from pydantic import JsonValue

from quantlab import models, provenance, sessions
from quantlab.config import ExperimentConfig, SearchConfig, digest, expand
from quantlab.contracts.forecasts import Forecast, concatenate
from quantlab.contracts.models import Forecaster
from quantlab.contracts.panel import Panel, future_variance
from quantlab.contracts.runs import Permit, RunRecord, SpanName
from quantlab.contracts.tables import Table, TableReader, truth
from quantlab.errors import UserError
from quantlab.evaluation.losses import qlike
from quantlab.runs import StoredBlock, Unfinished
from quantlab.walkforward import SealedPeriodError, blocks, walk
from quantlab.workspace import LEARNED, Job, Workspace

log = logging.getLogger(__name__)
SILENCE = 10.0  # seconds between two lines about the same walk


def settings_digest(experiment: ExperimentConfig) -> str:
    """Of the data, the model with its defaults, the refits and the seeds: what a plan promises to run."""
    spans: tuple[SpanName, ...] = get_args(SpanName)
    promised = {
        "id": "",
        "hypothesis": None,
        "keep_model": True,
        "model": models.settle(experiment.model),
        "seeds": {span: len(experiment.seeds_of(span)) for span in spans},
    }
    return digest(experiment.model_copy(update=promised))


def run(space: Workspace, experiment: ExperimentConfig, span: SpanName, seed: int, *, again: bool = False) -> RunRecord:
    """One seed over one span. In the sealed one it needs a permit that names these same settings."""
    return _run(space, space.job(experiment, span, seed), again=again)


def run_all(space: Workspace, experiment: ExperimentConfig, span: SpanName) -> tuple[RunRecord, ...]:
    """Every seed that the experiment asks for in that span."""
    return tuple(run(space, experiment, span, seed) for seed in experiment.seeds_of(span))


def search(space: Workspace, config: SearchConfig, span: SpanName) -> tuple[RunRecord, ...]:
    """Every trial, over the whole span if the file says so and from its first scored origin if not."""
    if span not in ("A", "B"):
        raise UserError(f"nothing is scored in {span}: a search needs A or B")
    first = None if config.whole else space.protocol.scored[span].first
    return tuple(
        _run(space, space.job(trial, span, seed, first)) for trial in expand(config) for seed in trial.seeds_of(span)
    )


def _run(space: Workspace, job: Job, *, again: bool = False) -> RunRecord:
    permit = _permit(space, job)
    for name in space.sources(job.experiment):
        for before in LEARNED[job.span]:
            run_all(space, space.experiment(name), before)
    code = provenance.code(*_modules(job.experiment))
    if not again and (record := _done(space, job, code)):
        return record
    with space.runs.unfinished(job.fingerprint) as pending:
        # another process may have finished it while this one waited for its turn
        if not again and (record := _done(space, job, code)):
            return record
        return _attempt(space, job, permit, code, pending)


def _done(space: Workspace, job: Job, code: str) -> RunRecord | None:
    record = space.finished(job)
    if record is not None and record.code != code:
        log.warning("%s was made with other code: --again repeats it", record.id)
    return record


def _modules(experiment: ExperimentConfig) -> list[str]:
    """What decides the numbers: the walk, the panel and the components that this experiment names."""
    placebo = [] if experiment.data.placebo is None else [f"quantlab.placebos.{experiment.data.placebo}"]
    features = [f"quantlab.features.{name}" for name in experiment.data.features]
    model = f"quantlab.models.{experiment.model.name}"
    return ["quantlab.walkforward", "quantlab.workspace", model, *features, *placebo]


def _permit(space: Workspace, job: Job) -> Permit | None:
    """Nothing outside the sealed period. Inside, the permit, if all is still as it was when the plan was opened."""
    if job.schedule.last < space.protocol.sealed_from:
        return None
    permit, name = space.permit(), job.experiment.id
    if permit is None:
        raise SealedPeriodError(f"origins from {space.protocol.sealed_from} on wait for a plan that nobody has opened")
    plan = space.plan()
    if name not in plan.experiments:
        raise SealedPeriodError(f"'{name}' is not in the plan")
    same = {
        "the plan": digest(plan) == permit.plan_sha256,
        "the list of experiments": plan.experiments == permit.experiments,  # the permit only has a copy
        "the protocol": plan.protocol_sha256 == digest(space.protocol),
        "the data": plan.data_version == space.tables.version,
        "the dates": permit.first <= job.schedule.first and job.schedule.last <= permit.last,
        f"the settings of '{name}'": plan.experiments[name] == settings_digest(job.experiment),
    }
    if changed := [what for what, equal in same.items() if not equal]:
        raise SealedPeriodError(f"{' and '.join(changed)} changed after the plan was opened")
    return permit


class _Reading:
    """The same tables, and a note of the ones that somebody looked at."""

    def __init__(self, tables: TableReader) -> None:
        self._tables = tables
        self._seen: set[Table] = set()

    @property
    def version(self) -> str:
        return self._tables.version

    @property
    def versions(self) -> Mapping[Table, str]:
        return self._tables.versions

    def scan(self, table: Table, known_by: datetime) -> pl.LazyFrame:
        self._seen.add(table)
        return self._tables.scan(table, known_by)

    @property
    def seen(self) -> dict[str, str]:
        return {str(table): self.versions[table] for table in sorted(self._seen)}


@cache
def _checkout() -> provenance.Checkout:
    """Of when the process started: a commit during a long search does not reach the code in memory."""
    return provenance.checkout()


def _attempt(space: Workspace, job: Job, permit: Permit | None, code: str, pending: Unfinished) -> RunRecord:
    """Walk from wherever an earlier process stopped, and publish what comes out. A mistake is published too."""
    name, started = space.runs.start(job.fingerprint)
    clock, made, experiment = time.perf_counter(), _checkout(), job.experiment
    reading, inputs = _Reading(space.tables), space.inputs(experiment, job.span)
    spec = models.get(experiment.model.name)
    days, _ = sessions.between(job.schedule.first, job.schedule.last)
    panel: Panel | None = None
    stored: list[StoredBlock] = []
    before = 0.0
    model: Forecaster | None = None

    def describe(metrics: dict[str, float], fault: BaseException | None = None) -> RunRecord:
        """The record of what there is until now."""
        reports = [block.report for block in stored]
        return RunRecord(
            id=name,
            experiment=experiment.id,
            hypothesis=experiment.hypothesis,
            state="interrupted" if isinstance(fault, KeyboardInterrupt) else "failed" if fault else "finished",
            started_at=started,
            seconds=before + time.perf_counter() - clock,
            commit=made.commit,
            clean_tree=made.clean,
            command=(Path(sys.argv[0]).name, *sys.argv[1:]),
            config=experiment.model_dump(mode="json"),
            protocol_sha256=digest(space.protocol),
            lock_sha256=made.lock_sha256,
            fingerprint=job.fingerprint,
            code=code,
            inputs=inputs,
            span=job.span,
            data_version=space.tables.version,
            tables=reading.seen,
            truth=truth(space.tables.versions),
            card=spec.card,
            parameters=reports[-1].parameters if reports else 0,
            seed=job.seed,
            precision=reports[-1].precision if reports else None,
            deterministic=all(report.deterministic for report in reports),
            first_origin=days[0].item(),
            last_origin=days[-1].item(),
            hardware=provenance.hardware(space.runtime),
            fits=() if panel is None else tuple(_fits(panel, job, stored)),
            metrics=metrics,
            artifacts=(),
            permit_sha256=permit.plan_sha256 if permit else None,
            error=f"{type(fault).__name__}: {fault}" if fault else None,
        )

    try:
        panel = replace(space, tables=reading).panel(job.span, experiment.data, job.seed)
        total = sum(1 for _ in blocks(panel, job.schedule))
        made_with = {"fingerprint": job.fingerprint, "tables": reading.seen, "inputs": list(inputs), "code": code}
        stored += pending.blocks(made_with)[: total - 1]  # the last one is walked again: its model goes with the run
        before = sum(block.seconds for block in stored)
        lap = said = time.perf_counter()
        values, limit = experiment.model.params, space.protocol.sealed_from
        for piece in walk(spec, values, panel, job.schedule, job.seed, space.runtime, limit, permit, len(stored)):
            block = StoredBlock(piece.forecast, piece.report, time.perf_counter() - lap)
            pending.add(block)
            stored.append(block)  # not before: notes that JSON cannot write would also spoil the record of the failure
            model, lap = piece.model, time.perf_counter()
            if lap - said > SILENCE:
                said = lap
                log.info("%s, %s, seed %s: %s of %s blocks", experiment.id, job.span, job.seed, len(stored), total)
        forecast = concatenate([block.forecast for block in stored])
        record = describe(_scores(space, job.span, panel, forecast))
        save = model.save if model is not None and experiment.keep_model else None
        return space.runs.publish(record, panel, forecast, [block.report for block in stored], save)
    except (Exception, KeyboardInterrupt) as fault:
        with suppress(FileExistsError):  # Ctrl-C can also arrive when the finished run is already in its place
            space.runs.publish(describe({}, fault), panel, None, [block.report for block in stored])
        raise


def _fits(panel: Panel, job: Job, stored: Sequence[StoredBlock]) -> Iterator[dict[str, JsonValue]]:
    days = panel.sessions
    # `stored` goes first: where the history is too short for a fit, asking for a block is an error
    for left, block in zip(stored, blocks(panel, job.schedule), strict=False):
        # JSON has no word for what is not a number, and a model may report one after hours of work
        details: JsonValue = json.loads(json.dumps(dict(left.report.details)), parse_constant=lambda _: None)
        yield {
            "fit_from": str(days[block.window.first]),
            "fit_to": str(days[block.window.last]),
            "origins_from": str(days[block.origins[0]]),
            "origins_to": str(days[block.origins[-1]]),
            "parameters": left.report.parameters,
            "seconds": left.seconds,
            "details": details,
        }


def _scores(space: Workspace, span: SpanName, panel: Panel, forecast: Forecast) -> dict[str, float]:
    """A first look at the validation. Methods are compared by `evaluate`, over the rows where all of them speak."""
    if span not in ("A", "B") or forecast.variance is None:
        return {}
    inside = space.protocol.scored_rows(panel, span)[forecast.origins]
    found: dict[str, float] = {}
    for h, horizon in enumerate(forecast.horizons):
        loss = qlike(future_variance(panel, horizon).value[forecast.origins], forecast.variance[..., h])[inside]
        if np.isfinite(loss).any() and np.isfinite(mean := np.nanmean(loss)):
            found[f"qlike_{horizon}"] = float(mean)
    return found
