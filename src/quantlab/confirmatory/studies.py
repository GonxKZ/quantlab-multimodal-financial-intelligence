"""Score a study of the workspace and leave its figures in `results/`. Of the test period, only with its permit."""

import logging
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

from quantlab import provenance
from quantlab.config import ExperimentConfig, digest
from quantlab.confirmatory.opening import granted
from quantlab.contracts.forecasts import Forecast, concatenate
from quantlab.contracts.panel import HORIZONS, Panel
from quantlab.contracts.runs import Method, Permit, RunRecord, SpanName, Study, WindowName
from quantlab.contracts.tables import truth
from quantlab.errors import UserError
from quantlab.evaluation.contrasts import DECIDES
from quantlab.evaluation.published import Made, Published, Ran, place
from quantlab.evaluation.resampling import resample
from quantlab.evaluation.scoring import Ground, Line, Scores, Spoken, means, score
from quantlab.features.regimes.simple import agitated
from quantlab.methods import average, combine
from quantlab.workspace import HISTORY, Workspace

log = logging.getLogger(__name__)

SPANS: Final[Mapping[WindowName, SpanName]] = {"A": "A", "B": "B", "1": "test", "2": "test"}


def evaluate(space: Workspace, study: Study) -> Published:
    """Every method of the study on the rows where all of them have a number, and the summaries that go with it."""
    clock, span = time.perf_counter(), SPANS[study.window]
    permit = granted(space, study) if span == "test" else None
    methods = {name: space.method(name) for name in (study.reference, *study.methods)}
    records = _records(space, methods.values(), span)
    if permit and (other := [r.id for r in records if r.span == "test" and r.permit_sha256 != permit.plan_sha256]):
        raise UserError(f"{', '.join(other)} ran with another plan")
    panel = space.panel(span)
    ground = ground_of(space, study.window, panel, study.places)
    said: dict[str, tuple[Spoken, ...]] = {}
    levels: dict[str, dict[str, int]] = {}
    for name, method in methods.items():
        log.info("%s: %s", study.id, name)
        forecast = space.forecast(method, span, panel)
        said[name], levels[name] = ground.hear(name, forecast), _levels(ground, forecast)
    scores = score(ground, said, study.reference)
    seeds = _seeds(space, methods, span, panel, ground, scores)
    found = place(space.results, study)
    found.write(_made(space, study, methods, records, levels, permit, time.perf_counter() - clock), scores)
    found.add_all({"seeds": _table(seeds), "many": _table(_many(found, study.reference, list(scores.daily)))})
    return found


def ground_of(space: Workspace, window: WindowName, panel: Panel, places: int | None = None) -> Ground:
    return Ground.of(panel, space.protocol.scored_rows(panel, window, places), HORIZONS, agitated(panel))


def code_of(experiment: ExperimentConfig) -> str:
    """Digest of the modules that make its numbers, as `quantlab run` writes it in the record."""
    data = experiment.data
    named = [f"quantlab.features.{name}" for name in data.features]
    named += [f"quantlab.placebos.{data.placebo}"] if data.placebo else []
    return provenance.code(
        "quantlab.walkforward", "quantlab.workspace", f"quantlab.models.{experiment.model.name}", *named
    )


def _records(space: Workspace, methods: Iterable[Method], span: SpanName) -> list[RunRecord]:
    """The runs behind some methods, those of the years that their steps look back to included."""
    found: dict[str, RunRecord] = {}
    for name in dict.fromkeys(part for method in methods for part in method.parts):
        experiment = space.experiment(name)
        for before in _spans(experiment, span):
            found |= {record.id: record for record in space.stored(experiment, before)}
    if len({record.truth for record in found.values()}) > 1:
        raise UserError("some of these runs were made with other prices or another universe: they cannot be compared")
    return list(found.values())


def _spans(experiment: ExperimentConfig, span: SpanName) -> Sequence[SpanName]:
    """Who is scored in one window starts early enough to have its own past."""
    return HISTORY[span] if experiment.only is None else (span,)


def _levels(ground: Ground, forecast: Forecast) -> dict[str, int]:
    """How many of the scored sessions have each level of cleanliness."""
    names, many = np.unique(forecast.cleanliness[np.isin(forecast.origins, ground.origins)], return_counts=True)
    return dict(zip(names.tolist(), many.tolist(), strict=True))


def _seeds(
    space: Workspace, methods: Mapping[str, Method], span: SpanName, panel: Panel, ground: Ground, scores: Scores
) -> list[Line]:
    """What each seed would have scored alone, for the methods that are one experiment with several.

    Nobody chooses among them: the mean of the seeds is what competes.
    """
    lines: list[Line] = []
    for name, method in methods.items():
        if len(method.parts) > 1:
            continue
        experiment = space.experiment(method.parts[0])
        records, (*earlier, _) = space.stored(experiment, span), _spans(experiment, span)
        if len(records) == 1:
            continue
        past = [average([space.runs.forecast(r.id, panel) for r in space.stored(experiment, s)]) for s in earlier]
        for record in records:
            whole = concatenate([*past, space.runs.forecast(record.id, panel)])
            spoken = ground.hear(name, combine(method, panel, lambda _, whole=whole: [whole]))
            lines += [{"method": name, "seed": record.seed} | line for line in means(ground, spoken, scores)]
    return lines


def _many(found: Published, reference: str, names: Sequence[str]) -> list[Line]:
    """The tests over all the methods at once, from the daily losses that have just been published."""
    lines: list[Line] = []
    tables = {name: found.daily(name) for name in names}
    for quantity, metric in DECIDES.items():
        for horizon in HORIZONS:
            column = f"{metric}_{horizon}"
            losses = {name: t[column].cast(pl.Float64).to_numpy() for name, t in tables.items() if column in t.columns}
            if reference in losses:
                lines += [{"quantity": quantity, "horizon": horizon} | line for line in resample(losses, reference)]
    return lines


def _table(lines: Sequence[Line]) -> pl.DataFrame:
    return pl.DataFrame(lines, infer_schema_length=None)


def _made(
    space: Workspace,
    study: Study,
    methods: Mapping[str, Method],
    records: Sequence[RunRecord],
    levels: dict[str, dict[str, int]],
    permit: Permit | None,
    seconds: float,
) -> Made:
    checkout, families = provenance.checkout(), {record.experiment: record.card.family for record in records}
    codes = {name: code_of(space.experiment(name)) for name in families}
    return Made(
        study=study,
        methods=tuple(methods.values()),
        families={name: tuple(sorted({families[part] for part in m.parts})) for name, m in methods.items()},
        cleanliness=levels,
        experiments={record.experiment: record.config for record in records},
        runs=tuple(
            Ran(
                id=record.id,
                experiment=record.experiment,
                span=record.span,
                seed=record.seed,
                seconds=round(record.seconds, 2),
                parameters=record.parameters,
                commit=record.commit,
                clean_tree=record.clean_tree,
                other_code=record.code != codes[record.experiment],
            )
            for record in records
        ),
        command=(Path(sys.argv[0]).name, *sys.argv[1:]),
        commit=checkout.commit,
        clean_tree=checkout.clean,
        written_at=datetime.now(UTC),
        seconds=round(seconds, 1),
        data_version=space.tables.version,
        truth=truth(space.tables.versions),
        protocol_sha256=digest(space.protocol),
        permit_sha256=permit.plan_sha256 if permit else None,
        hardware=provenance.hardware(space.runtime),
    )
