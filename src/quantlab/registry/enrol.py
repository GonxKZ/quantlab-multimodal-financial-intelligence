"""From runs on disk to a numbered version: a whole method, with the models that feed another one."""

import shutil
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from quantlab import models
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.panel import Panel, future_variance
from quantlab.contracts.runs import Method, RunRecord, SpanName
from quantlab.contracts.tables import truth
from quantlab.errors import UserError
from quantlab.evaluation.losses import qlike
from quantlab.registry.cards import Card, Part
from quantlab.registry.store import Registry
from quantlab.runs import RunStore
from quantlab.workspace import HISTORY, LEARNED, Workspace


def register(space: Workspace, registry: Registry, method: Method, span: SpanName, name: str, by: str) -> int:
    """Copy what the runs of a method said and the weights of their last fit, and give the version a number."""
    parts, records = _parts(space, method, span)
    panel = space.panel(span)
    said = space.forecast(method, span, panel)  # the method works as a whole before it has a number
    card = Card(
        name=name,
        version=1,
        created_at=datetime.now(UTC).replace(microsecond=0),
        by=by,
        method=method,
        parts=parts,
        span=span,
        protocol=space.protocol,
        assets=panel.assets,
        data_version=space.tables.version,
        truth=truth(space.tables.versions),
        last_origin=panel.sessions[said.origins[-1]].item(),
        permit_sha256=next((record.permit_sha256 for record in records if record.permit_sha256), None),
        metrics=_scores(space, span, panel, said),
    )

    def fill(folder: Path, number: int) -> None:
        for record in records:
            _copy(space.runs, record.id, folder / "parts" / record.id, weights=record.span == span)
        numbered = card.model_copy(update={"version": number})
        (folder / "card.json").write_text(numbered.model_dump_json(indent=1), encoding="utf-8")

    return registry.add(name, fill)


def _parts(space: Workspace, method: Method, span: SpanName) -> tuple[dict[str, Part], list[RunRecord]]:
    """The experiments of a method and the ones that feed them, each with the runs that the study reads of it."""
    needed: dict[str, tuple[SpanName, ...]] = {}

    def need(name: str, *, feeds: bool) -> None:
        experiment = space.experiment(name)
        for source in space.sources(experiment):
            need(source, feeds=True)
        spans = LEARNED[span] if feeds else HISTORY[span] if experiment.only is None else (span,)
        needed[name] = max(needed.get(name, ()), spans, key=len)  # each of the three contains the ones after it

    for name in method.parts:
        need(name, feeds=False)
    parts: dict[str, Part] = {}
    records: list[RunRecord] = []
    for name, spans in needed.items():
        experiment = space.experiment(name)
        if experiment.data.placebo is not None:
            raise UserError(f"{name} breaks its data on purpose: it is a control, not something to serve")
        if not experiment.keep_model:
            raise UserError(f"{name} does not keep its model: without `keep_model = false`, run it --again")
        found: dict[SpanName, tuple[RunRecord, ...]] = {each: space.stored(experiment, each) for each in spans}
        parts[name] = Part(
            experiment=experiment.model_copy(update={"model": models.settle(experiment.model)}),
            model=models.get(experiment.model.name).card,
            runs={each: tuple(record.id for record in said) for each, said in found.items()},
            fitted_to=date.fromisoformat(str(found[span][-1].fits[-1]["fit_to"])),
            parameters=found[span][-1].parameters,
        )
        records += [record for said in found.values() for record in said]
    return parts, records


def _copy(runs: RunStore, run: str, place: Path, *, weights: bool) -> None:
    """`RunStore` reads the copy too, so its files are checked again against the ones that the run wrote."""
    place.mkdir(parents=True)
    for name in ("run.json", "forecasts.parquet"):
        shutil.copyfile(runs.folder / run / name, place / name)
    if weights:
        shutil.copytree(runs.model(run), place / "model")


def _scores(space: Workspace, span: SpanName, panel: Panel, said: Forecast) -> dict[str, float]:
    """QLIKE of the method in its validation. The test period is only scored by `evaluate`."""
    if span not in ("A", "B") or said.variance is None:
        return {}
    inside = space.protocol.scored_rows(panel, span)[said.origins]
    found: dict[str, float] = {}
    for h, horizon in enumerate(said.horizons):
        loss = qlike(future_variance(panel, horizon).value[said.origins], said.variance[..., h])[inside]
        if np.isfinite(loss).any() and np.isfinite(mean := np.nanmean(loss)):
            found[f"qlike_{horizon}"] = float(mean)
    return found
