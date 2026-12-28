"""What every command opens before it works: settings, protocol, tables and stored runs."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from quantlab import models
from quantlab.assemble import assemble, delayed, with_forecast
from quantlab.config import (
    DataConfig,
    ExperimentConfig,
    Protocol,
    Schedule,
    SearchConfig,
    Settings,
    named,
    read,
)
from quantlab.contracts.components import PlaceboSpec, ReaderSpec
from quantlab.contracts.forecasts import Forecast, concatenate
from quantlab.contracts.models import Component, Runtime
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Method, Permit, Plan, RunRecord, SpanName, Study
from quantlab.contracts.tables import TableReader
from quantlab.discovery import load
from quantlab.errors import ConfigError, UnknownNameError, UserError
from quantlab.methods import average, combine
from quantlab.runs import RunStore

# A step corrects a method with what the method itself said before. A model that corrects another one also learns from
# the years of `stack`, and both validations are apart.
HISTORY: Final[Mapping[SpanName, tuple[SpanName, ...]]] = {
    "A": ("A",),
    "stack": ("stack",),
    "B": ("B",),
    "test": ("B", "test"),
}
LEARNED: Final[Mapping[SpanName, tuple[SpanName, ...]]] = {
    **HISTORY,
    "B": ("stack", "B"),
    "test": ("stack", "B", "test"),
}


class MissingRunError(UserError, LookupError):
    """Somebody needs what an experiment said, and nobody has run it with the settings and the tables of today."""


@dataclass(frozen=True, slots=True)
class Job:
    """One seed of an experiment over one span, with its defaults written out and its dates in place."""

    experiment: ExperimentConfig
    span: SpanName
    seed: int
    schedule: Schedule
    fingerprint: str


@dataclass(frozen=True, slots=True)
class Workspace:
    settings: Settings
    protocol: Protocol
    tables: TableReader
    runs: RunStore

    @classmethod
    def open(cls, settings: Settings | None = None, data_version: str | None = None) -> "Workspace":
        """From the environment. The service asks for the newest data; a study, always for the one of its protocol."""
        try:
            settings = settings or Settings()
        except ValidationError as error:
            raise ConfigError(f"the variables that start with QUANTLAB_: {error}") from error
        protocol = read(settings.configs / "protocol.toml", Protocol)
        reader = load("quantlab.readers", protocol.reader, ReaderSpec)
        tables = reader.open(data_version or protocol.data_version, settings.data)
        return cls(settings, protocol, tables, RunStore(settings.runs))

    @property
    def runtime(self) -> Runtime:
        weights = self.settings.weights
        return Runtime(self.settings.device, self.settings.threads, weights if weights.is_dir() else None)

    @property
    def results(self) -> Path:
        return self.settings.results

    def experiment(self, name: str) -> ExperimentConfig:
        """`trees.xgboost` is `configs/experiments/trees/xgboost.toml`, and the file must say so."""
        return named(self.settings.configs / "experiments", name, ExperimentConfig)

    def search(self, name: str) -> SearchConfig:
        return named(self.settings.configs / "search", name, SearchConfig)

    def method(self, name: str) -> Method:
        """Its file, or an experiment on its own with the level corrected."""
        try:
            return named(self.settings.configs / "methods", name, Method)
        except UnknownNameError as no_method:
            try:
                experiment = self.experiment(name)
            except UnknownNameError as error:
                raise UnknownNameError(
                    f"'{name}' is neither a method nor an experiment; {no_method}; {error}"
                ) from error
        return Method(id=experiment.id, parts=(experiment.id,), part_steps=(Component(name="level"),))

    def study(self, name: str) -> Study:
        return named(self.settings.configs / "studies", name, Study)

    def plan(self) -> Plan:
        file = self.results / "plan.json"
        if not file.is_file():
            raise UserError(f"there is no plan in {file}")
        return _parsed(file, file.read_text(encoding="utf-8"), Plan)

    def permit(self) -> Permit | None:
        """Last line of `openings.jsonl`, or nothing when the test period was never opened."""
        file = self.results / "openings.jsonl"
        lines = file.read_text(encoding="utf-8").splitlines() if file.is_file() else []
        return _parsed(file, lines[-1], Permit) if lines else None

    def job(self, experiment: ExperimentConfig, span: SpanName, seed: int, first: date | None = None) -> Job:
        """`first` skips origins that nobody will use, as in a search that only looks at what is scored."""
        settled = experiment.model_copy(update={"model": models.settle(experiment.model)})
        if first is None and experiment.only is not None:
            first = self.protocol.shortly_before(experiment.only)
        schedule = self.protocol.schedule(experiment.refit, span, first)
        if schedule.first > schedule.last:
            raise UserError(f"{experiment.id} is only scored in window {experiment.only}, and {span} ends before")
        fingerprint = settled.fingerprint(self.protocol, span, schedule, seed)
        return Job(settled, span, seed, schedule, fingerprint)

    def finished(self, job: Job) -> RunRecord | None:
        """The run of this job with the tables and the inputs of today, if there is one."""
        try:
            inputs = self.inputs(job.experiment, job.span)
        except MissingRunError:
            return None
        return self.runs.finished(job.fingerprint, self.tables.versions, inputs)

    def stored(self, experiment: ExperimentConfig, span: SpanName) -> tuple[RunRecord, ...]:
        """One run per seed that the experiment asks for. A missing one is an error: nobody chooses a seed."""
        found: list[RunRecord] = []
        for seed in experiment.seeds_of(span):
            record = self.finished(self.job(experiment, span, seed))
            if record is None:
                raise MissingRunError(
                    f"{experiment.id} has not said anything over {span} with seed {seed}, its settings and the tables "
                    f"of today: quantlab run {experiment.id} --span {span}"
                )
            found.append(record)
        return tuple(found)

    def inputs(self, experiment: ExperimentConfig, span: SpanName) -> tuple[str, ...]:
        """The runs that this experiment reads over a span, those of the years before included."""
        return tuple(
            record.id
            for name in self.sources(experiment)
            for before in LEARNED[span]
            for record in self.stored(self.experiment(name), before)
        )

    def sources(self, experiment: ExperimentConfig, behind: tuple[str, ...] = ()) -> tuple[str, ...]:
        """The experiments whose forecasts this one reads as a feature."""
        behind = (*behind, experiment.id)
        found = tuple(dict.fromkeys(name for names in experiment.data.stacked.values() for name in names))
        for name in found:
            if name in behind:
                raise ConfigError(f"'{name}' feeds itself through '{experiment.id}'")
            self.sources(self.experiment(name), behind)
        return found

    def panel(self, span: SpanName, data: DataConfig | None = None, seed: int = 0, last: date | None = None) -> Panel:
        """Features and texts, late if so asked, then the substitute, then what other runs said.

        `last` is for the service, which goes on after the last day of the study.
        """
        data, dates = data or DataConfig(), self.protocol.spans[span]
        panel = assemble(
            self.tables,
            dates.panel_from,
            last or dates.last,
            self.protocol.market,
            data.features,
            data.texts,
            dates.text_cutoff,
        )
        if data.delay:
            panel = delayed(panel, data.delay)
        if data.placebo:
            panel = load("quantlab.placebos", data.placebo, PlaceboSpec).apply(panel, seed)
        for label, sources in data.stacked.items():
            said = [self._said(self.experiment(name), LEARNED[span], panel) for name in sources]
            panel = with_forecast(panel, label, average(said))
        return panel

    def forecast(self, method: Method, span: SpanName, panel: Panel) -> Forecast:
        """Every seed of every part, the average and its steps. In the test span, the history is span B."""

        def seeds_of(name: str) -> list[Forecast]:
            experiment = self.experiment(name)
            # who is scored in one window starts early enough to have its own history
            spans = HISTORY[span] if experiment.only is None else (span,)
            return [self._said(experiment, spans, panel)]

        return combine(method, panel, seeds_of)

    def _said(self, experiment: ExperimentConfig, spans: Sequence[SpanName], panel: Panel) -> Forecast:
        """Average of the seeds in each span, one span after another: they may ask for a different number of them."""
        return concatenate(
            [
                average([self.runs.forecast(record.id, panel) for record in self.stored(experiment, span)])
                for span in spans
            ]
        )


def _parsed[T: Plan | Permit](file: Path, text: str, kind: type[T]) -> T:
    try:
        return kind.model_validate_json(text)
    except ValidationError as error:
        raise ConfigError(f"{file}: {error}") from error
