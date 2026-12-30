"""Close the list of questions before anybody looks at the test period, with what each one could answer.

A draft says what is asked. What to expect and how much noise there is come from the validation studies that are
already published, and from there whether the test can tell. Nobody writes those numbers by hand.
"""

from collections.abc import Iterable, Mapping
from typing import Final, Literal

import numpy as np
import polars as pl
from pydantic import Field

from quantlab import sessions
from quantlab.config import Protocol, digest
from quantlab.confirmatory.detectable import detectable
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import HORIZONS
from quantlab.contracts.runs import Contrast, Method, Plan, Study
from quantlab.errors import ConfigError
from quantlab.evaluation.comparison import ordinates
from quantlab.evaluation.contrasts import DECIDES, Quantity, compare, state_of
from quantlab.evaluation.published import Published, place
from quantlab.experiments import settings_digest
from quantlab.workspace import Workspace

# Relative gain that would change what somebody does. The mean and the tail have no natural percentage.
MATTERS: Final[Mapping[Quantity, float | None]] = {
    "variance": 0.01,
    "distribution": 0.0025,
    "return": None,
    "tail": None,
}


class Question(Strict):
    """One contrast, before knowing whether it can be answered."""

    id: str
    hypothesis: str
    study: str  # of the test period
    measured_in: tuple[str, ...]  # validation studies that have both methods, in the order of their dates
    quantity: Quantity
    horizon: int
    candidate: str
    reference: str
    condition: Literal["high_volatility"] | None = None  # whether the gain is larger in that state
    confirmatory: bool = True


class Draft(Strict):
    """A TOML file that a person writes. `quantlab plan write` makes the plan out of it."""

    studies: tuple[str, ...]  # what will be scored of the test period, by the names under `configs/studies`
    weights: dict[str, str] = Field(default_factory=dict)  # pretrained model -> digest of its weights
    contrasts: tuple[Question, ...]


def close(space: Workspace, draft: Draft) -> Plan:
    if (space.results / "openings.jsonl").exists():
        raise ConfigError("the test period is already open: a list of questions that is written now has seen it")
    studies = {name: space.study(name) for name in draft.studies}
    if early := [name for name, study in studies.items() if study.window not in {"1", "2"}]:
        raise ConfigError(f"{', '.join(early)}: a plan is about the windows of the test period, 1 and 2")
    if len({question.id for question in draft.contrasts}) < len(draft.contrasts):
        raise ConfigError("two contrasts have the same id")
    methods = {name: space.method(name) for study in studies.values() for name in (study.reference, *study.methods)}
    return Plan(
        protocol_sha256=digest(space.protocol),
        data_version=space.tables.version,
        experiments=_experiments(space, methods.values()),
        weights=draft.weights,
        methods=tuple(methods.values()),
        studies=tuple(studies.values()),
        contrasts=tuple(_measured(space, question, studies) for question in draft.contrasts),
    )


def _experiments(space: Workspace, methods: Iterable[Method]) -> dict[str, str]:
    """What will run in the test period: the parts of each method and whatever they read from others."""
    found: dict[str, str] = {}
    pending = [name for method in methods for name in method.parts]
    while pending:
        name = pending.pop(0)
        if name not in found:
            experiment = space.experiment(name)
            found[name] = settings_digest(experiment)
            pending += space.sources(experiment)
    return found


def _measured(space: Workspace, question: Question, studies: Mapping[str, Study]) -> Contrast:
    """The gain and the noise of the validation years together, one after another, and what the test could see."""
    study = studies.get(question.study)
    if study is None:
        raise ConfigError(f"{question.id}: the study '{question.study}' is not in the draft")
    if absent := {question.candidate, question.reference} - {study.reference, *study.methods}:
        raise ConfigError(f"{question.id}: {', '.join(sorted(absent))} is not in the study '{study.id}'")
    if question.horizon not in HORIZONS:
        raise ConfigError(f"{question.id}: nobody forecasts {question.horizon} sessions ahead")
    before = [_validation(space, question, name) for name in question.measured_in]
    candidate, reference = (
        pl.concat([each.daily(name) for each in before], how="diagonal")
        for name in (question.candidate, question.reference)
    )
    state = None if question.condition is None else np.concatenate([state_of(each.table("days")) for each in before])
    answer = compare(candidate, reference, DECIDES[question.quantity], question.horizon, state)
    if not np.isfinite([answer.gain, answer.noise]).all():
        raise ConfigError(f"{question.id}: {', '.join(question.measured_in)} have too few sessions to expect anything")
    dates = _sessions(space.protocol, study, question.horizon)
    seen = detectable(answer.noise, dates)
    return Contrast(
        id=question.id,
        hypothesis=question.hypothesis,
        study=question.study,
        quantity=question.quantity,
        horizon=question.horizon,
        candidate=question.candidate,
        reference=question.reference,
        metric=DECIDES[question.quantity],
        condition=question.condition,
        confirmatory=question.confirmatory,
        ordinates=ordinates(dates),
        smallest_that_matters=MATTERS[question.quantity],
        expected=answer.gain,
        noise=answer.noise,
        detectable=seen,
        decidable=seen < abs(answer.gain),
    )


def _validation(space: Workspace, question: Question, name: str) -> Published:
    study = space.study(name)
    if study.window in {"1", "2"}:
        raise ConfigError(f"{question.id}: '{name}' is scored in the test period, and a plan comes before it")
    found = place(space.results, study)
    made = found.made
    if (made.data_version, made.protocol_sha256) != (space.tables.version, digest(space.protocol)):
        raise ConfigError(f"'{name}' was scored with other data or another protocol: quantlab evaluate {name}")
    return found


def _sessions(protocol: Protocol, study: Study, horizon: int) -> int:
    """Origins of the window whose horizon ends before the data do."""
    window = protocol.scored[study.window]
    days, _ = sessions.between(window.first, protocol.spans["test"].last)
    inside = int(np.sum(days <= np.datetime64(window.last)))
    return min(inside, len(days) - horizon)
