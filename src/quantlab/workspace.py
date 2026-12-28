"""What every command opens before it works: settings, protocol, tables and stored runs."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from quantlab.config import DataConfig, ExperimentConfig, Protocol, SearchConfig, Settings
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Runtime
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Method, Permit, Plan, SpanName, Study
from quantlab.contracts.tables import TableReader
from quantlab.runs import RunStore


@dataclass(frozen=True, slots=True)
class Workspace:
    settings: Settings
    protocol: Protocol
    tables: TableReader
    runs: RunStore

    @classmethod
    def open(cls, settings: Settings | None = None, data_version: str | None = None) -> "Workspace":
        """From the environment. The service asks for the newest data; a study, always for the one of its protocol."""
        raise NotImplementedError

    @property
    def runtime(self) -> Runtime:
        raise NotImplementedError

    @property
    def results(self) -> Path:
        return self.settings.results

    def experiment(self, name: str) -> ExperimentConfig:
        """`trees.xgboost` is `configs/experiments/trees/xgboost.toml`, and the file must say so."""
        raise NotImplementedError

    def search(self, name: str) -> SearchConfig:
        raise NotImplementedError

    def method(self, name: str) -> Method:
        """Its file, or an experiment on its own with the level corrected."""
        raise NotImplementedError

    def study(self, name: str) -> Study:
        raise NotImplementedError

    def plan(self) -> Plan:
        raise NotImplementedError

    def permit(self) -> Permit | None:
        """Last line of `openings.jsonl`, or nothing when the test period was never opened."""
        raise NotImplementedError

    def panel(self, span: SpanName, data: DataConfig | None = None, seed: int = 0, last: date | None = None) -> Panel:
        """Features and texts, then the substitute, then what other runs said. `last` is for the service."""
        raise NotImplementedError

    def forecast(self, method: Method, span: SpanName, panel: Panel) -> Forecast:
        """Every seed of every part, the average and its steps. In the test span, the history is span B."""
        raise NotImplementedError
