"""Choose among the trials of a search, and write the experiment that goes on: nobody copies settings by hand."""

import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

import polars as pl

from quantlab import experiments, provenance
from quantlab.config import ExperimentConfig, SearchConfig, digest, expand
from quantlab.confirmatory import _toml
from quantlab.confirmatory.detectable import detectable
from quantlab.confirmatory.studies import ground_of
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Component, Strict
from quantlab.contracts.panel import HORIZONS, Panel
from quantlab.contracts.runs import Hardware, RunRecord
from quantlab.contracts.tables import truth
from quantlab.errors import UserError
from quantlab.evaluation.contrasts import Answer, compare
from quantlab.evaluation.published import save
from quantlab.evaluation.scoring import Line, Spoken, score
from quantlab.evaluation.selection import Choice
from quantlab.evaluation.selection import choose as rule
from quantlab.methods import average, corrected
from quantlab.workspace import MissingRunError, Workspace

log = logging.getLogger(__name__)

type Validation = Literal["A", "B"]

LOG_HAR: Final = "reference.log_har"  # with its default settings, what every trial of every search is measured with
DEFAULT: Final = "default"  # the settings of the search before changing any
LEVEL: Final = (Component(name="level"),)
MARK: Final = "# Written by quantlab evaluate --search"


class Searched(Strict):
    """What there is next to the table of the trials."""

    schema_version: Literal[1] = 1
    search: SearchConfig
    windows: tuple[Validation, ...]
    horizons: tuple[int, ...]  # whose mean decides
    chosen: str  # the trial
    experiment: str  # the file that was written with its settings
    reference: str
    reference_runs: tuple[str, ...]
    command: tuple[str, ...]
    commit: str | None
    clean_tree: bool
    written_at: datetime
    data_version: str
    truth: str
    protocol_sha256: str
    hardware: Hardware


@dataclass(frozen=True, slots=True)
class Chosen:
    experiment: ExperimentConfig
    choice: Choice
    table: pl.DataFrame  # one line per trial, window and horizon
    file: Path


def choose(
    space: Workspace,
    name: str,
    windows: Sequence[Validation] = ("A", "B"),
    horizon: int | None = None,
    write: str | None = None,
) -> Chosen:
    """Apply the rule and leave the table, its record and the experiment.

    With a `horizon`, only that one decides: a model that is one regression per horizon has the best settings of each.
    """
    config = space.search(name)
    trials = {trial.id: trial for trial in expand(config)}
    decides = HORIZONS if horizon is None else (horizon,)
    lines: list[Line] = []
    relative: dict[str, dict[str, float]] = {DEFAULT: {}} | {trial: {} for trial in trials}
    reference: list[str] = []
    for window in windows:
        answers, runs = _window(space, config, trials, window)
        reference += runs.pop(LOG_HAR)
        for trial, by_horizon in answers.items():
            relative[trial][window] = sum(1 - by_horizon[h].gain for h in decides) / len(decides)
            settings = {} if trial == DEFAULT else _settings(trials[trial], config)
            lines += [
                {"trial": trial, "settings": json.dumps(settings), "window": window, "horizon": h}
                | _line(answer)
                | {"runs": " ".join(runs[trial])}
                for h, answer in by_horizon.items()
            ]
    choice = rule(relative, DEFAULT)
    winner = config.base if choice.chosen == DEFAULT else trials[choice.chosen]
    ending = "" if horizon is None else f"_{horizon}"
    experiment = winner.model_copy(update={"id": write or f"{name}_chosen{ending}"})
    file = _write(space, experiment, name)
    table = pl.DataFrame(
        [
            line
            | {
                "mean": choice.means[line["trial"]],
                "chosen": line["trial"] == choice.chosen,
                "discarded": choice.discarded.get(line["trial"]),
            }
            for line in lines
        ],
        infer_schema_length=None,
    )
    _publish(space, f"{name}{ending}", config, tuple(windows), decides, choice, experiment, reference, table)
    return Chosen(experiment, choice, table, file)


def _window(
    space: Workspace, config: SearchConfig, trials: Mapping[str, ExperimentConfig], window: Validation
) -> tuple[dict[str, dict[int, Answer]], dict[str, list[str]]]:
    """Every trial, the default settings and the default Log-HAR, on the rows where all of them have a number."""
    first = None if config.whole else space.protocol.scored[window].first
    records = {name: _trial(space, config, trial, window, first) for name, trial in trials.items()}
    records[DEFAULT] = _default(space, config, window)
    records[LOG_HAR] = space.stored(space.experiment(LOG_HAR), window)
    if len({record.truth for several in records.values() for record in several}) > 1:
        raise UserError("some of these runs were made with other prices or another universe: they cannot be compared")
    panel = space.panel(window)
    ground, said = ground_of(space, window, panel), dict[str, tuple[Spoken, ...]]()
    for name, several in records.items():
        said[name] = ground.hear(name, _forecast(space, several, panel, corrects=config.whole))
    daily = score(ground, said, LOG_HAR).daily
    if silent := [name for name in records if name not in daily]:
        raise UserError(f"{', '.join(silent)} says nothing about the variance in window {window}")
    answers = {
        name: {h: compare(daily[name], daily[LOG_HAR], "qlike", h) for h in HORIZONS} for name in (DEFAULT, *trials)
    }
    return answers, {name: [record.id for record in several] for name, several in records.items()}


def _trial(
    space: Workspace, config: SearchConfig, trial: ExperimentConfig, window: Validation, first: date | None
) -> tuple[RunRecord, ...]:
    found = [space.finished(space.job(trial, window, seed, first)) for seed in trial.seeds_of(window)]
    if None in found:
        raise MissingRunError(f"{trial.id} has not run over {window}: quantlab search {config.id} --span {window}")
    return tuple(record for record in found if record)


def _default(space: Workspace, config: SearchConfig, window: Validation) -> tuple[RunRecord, ...]:
    """The settings that nobody changed. The rule needs them and a search does not run them, so they may run here."""
    base = config.base.model_copy(update={"id": f"{config.id}-{DEFAULT}"})
    log.info("%s: the default settings over %s", config.id, window)
    return experiments.search(space, config.model_copy(update={"base": base, "space": {}, "trials": 1}), window)


def _forecast(space: Workspace, records: Sequence[RunRecord], panel: Panel, *, corrects: bool) -> Forecast:
    """The level is corrected in the searches that walk the whole span. The others have no past to learn it from."""
    said = average([space.runs.forecast(record.id, panel) for record in records])
    return corrected(said, LEVEL if corrects else (), panel)


def _settings(trial: ExperimentConfig, config: SearchConfig) -> dict[str, object]:
    """What this trial changed."""
    found: dict[str, object] = {}
    for path in config.space:
        value: object = trial.model.params
        for step in path.split("."):
            value = value[step] if isinstance(value, dict) else None
        found[path] = value
    return found


def _line(answer: Answer) -> Line:
    """How much it loses for each unit that the default Log-HAR does, and how sure that is."""
    return {
        "sessions": answer.difference.sessions,
        "relative": 1 - answer.gain,
        "statistic": answer.difference.statistic,
        "p": answer.difference.p,
        "noise": answer.noise,
        "detectable": detectable(answer.noise, answer.difference.sessions),
    }


def _write(space: Workspace, experiment: ExperimentConfig, search: str) -> Path:
    """The file of the experiment. One that a person wrote is not touched."""
    folder = space.settings.configs / "experiments"
    file = folder.joinpath(*experiment.id.split(".")).with_suffix(".toml")
    if file.exists() and not file.read_text(encoding="utf-8").startswith(MARK):
        raise UserError(f"{file} was not written by a search: choose another name with --write")
    text = _toml.dumps(experiment.model_dump(mode="json", exclude_defaults=True))
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(f"{MARK} {search}\n{text}", encoding="utf-8")
    if space.experiment(experiment.id) != experiment:
        raise ValueError(f"{file} does not say what it had to")
    return file


def _publish(
    space: Workspace,
    name: str,
    config: SearchConfig,
    windows: tuple[Validation, ...],
    decides: tuple[int, ...],
    choice: Choice,
    experiment: ExperimentConfig,
    reference: Sequence[str],
    table: pl.DataFrame,
) -> None:
    checkout, folder = provenance.checkout(), space.results / "validation" / "search"
    save(folder / f"{name}.csv", table)
    searched = Searched(
        search=config,
        windows=windows,
        horizons=decides,
        chosen=choice.chosen,
        experiment=experiment.id,
        reference=LOG_HAR,
        reference_runs=tuple(reference),
        command=(Path(sys.argv[0]).name, *sys.argv[1:]),
        commit=checkout.commit,
        clean_tree=checkout.clean,
        written_at=datetime.now(UTC),
        data_version=space.tables.version,
        truth=truth(space.tables.versions),
        protocol_sha256=digest(space.protocol),
        hardware=provenance.hardware(space.runtime),
    )
    (folder / f"{name}.json").write_text(searched.model_dump_json(indent=1) + "\n", encoding="utf-8")
