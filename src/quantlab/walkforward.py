"""Fit and predict block after block. The model never holds a panel that reaches beyond the block it predicts."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from itertools import islice
from typing import Any

import numpy as np

from quantlab.config import Schedule
from quantlab.contracts.forecasts import FIELDS, Forecast, concatenate
from quantlab.contracts.models import FitReport, FitWindow, Forecaster, ModelSpec, Runtime
from quantlab.contracts.panel import HORIZONS, Compact, Panel, Rows
from quantlab.contracts.runs import Permit
from quantlab.errors import ConfigError, UserError

SAME = 1e-3  # relative: single precision and another size of batch move a forecast far less than this


@dataclass(frozen=True, slots=True)
class Block:
    window: FitWindow
    origins: Rows


@dataclass(frozen=True, slots=True)
class Piece:
    """What one block leaves: its forecasts, the notes of its fit, and the model, which the last block hands on."""

    block: Block
    forecast: Forecast
    report: FitReport
    model: Forecaster


class SealedPeriodError(UserError, PermissionError):
    """Someone asked for origins of a test period without a published plan."""


class LookAheadError(ValueError):
    """A forecast changes when the sessions after its origin disappear."""


def blocks(panel: Panel, schedule: Schedule) -> Iterator[Block]:
    first, last = (
        np.searchsorted(panel.sessions, np.datetime64(schedule.first)),
        panel.locate(np.datetime64(schedule.last)),
    )
    start = 0 if schedule.fit_from is None else int(np.searchsorted(panel.sessions, np.datetime64(schedule.fit_from)))
    for origin in range(int(first), last + 1, schedule.refit.every):
        begin = max(start, origin - schedule.refit.length + 1 if schedule.refit.window == "rolling" else 0)
        if origin - begin + 1 < schedule.refit.least:
            raise ConfigError(f"{schedule.refit.least} sessions are needed before {panel.sessions[origin]}")
        yield Block(FitWindow(begin, origin), np.arange(origin, min(origin + schedule.refit.every, last + 1)))


def walk(
    spec: ModelSpec[Any],
    values: Mapping[str, object],
    panel: Panel,
    schedule: Schedule,
    seed: int,
    runtime: Runtime,
    sealed_from: date,
    permit: Permit | None = None,
    done: int = 0,
) -> Iterator[Piece]:
    """Fit and predict each block, but for the first `done`, which an interrupted run already stored.

    The gap of `h` sessions between a fit and what it predicts comes from cutting the panel at the fit.
    """
    allowed = permit is not None and permit.first <= schedule.first and schedule.last <= permit.last
    if schedule.last >= sealed_from and not allowed:
        raise SealedPeriodError(f"origins from {sealed_from} on need a published plan")
    for block in islice(blocks(panel, schedule), done, None):
        model = spec.build(values, runtime)  # a new one: a fit never starts from what the last one learned
        report = model.fit(panel.until(block.window.last), block.window, HORIZONS, seed)
        forecast = model.predict(panel.until(int(block.origins[-1])), block.origins)
        _repeat_one(model, panel, block, forecast)
        yield Piece(block, forecast, report, model)


def walk_forward(
    spec: ModelSpec[Any],
    values: Mapping[str, object],
    panel: Panel,
    schedule: Schedule,
    seed: int,
    runtime: Runtime,
    sealed_from: date,
) -> Forecast:
    """The whole walk in memory, for tests and for the demo."""
    return concatenate([p.forecast for p in walk(spec, values, panel, schedule, seed, runtime, sealed_from)])


def _repeat_one(model: Forecaster, panel: Panel, block: Block, whole: Forecast) -> None:
    """Predict one origin of the block again, now with nothing after it in memory.

    A block shares one panel, so a model with a mistake could read the rest of the block. The contract tests look for
    that with small settings; this looks for it in every real run.
    """
    if len(block.origins) < 2:
        return
    k = int(np.random.default_rng(int(block.origins[0])).integers(len(block.origins) - 1))
    alone = model.predict(panel.until(int(block.origins[k])), block.origins[k : k + 1])
    for name in FIELDS:
        one: Compact | None = getattr(alone, name)
        among: Compact | None = getattr(whole, name)
        if one is None or among is None:
            continue
        if not np.allclose(one[0], among[k], rtol=SAME, atol=1e-7, equal_nan=True):
            raise LookAheadError(f"{name} at {panel.sessions[block.origins[k]]} depends on later sessions")
