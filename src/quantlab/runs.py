"""Runs on disk. A folder appears complete or does not appear, and nobody changes it afterwards."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import polars as pl

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import RunRecord, SpanName
from quantlab.contracts.tables import Table


class RunStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def records(self, experiment: str | None = None, span: SpanName | None = None) -> Iterator[RunRecord]:
        """Newest first, failed ones included."""
        raise NotImplementedError

    def record(self, run: str) -> RunRecord:
        raise NotImplementedError

    def finished(self, fingerprint: str, versions: Mapping[Table, str], inputs: Sequence[str]) -> RunRecord | None:
        """A run with those settings that read the same tables and the same runs: there is no need to repeat it."""
        raise NotImplementedError

    def forecast(self, run: str, panel: Panel) -> Forecast:
        """What the run said, on the rows and columns of `panel`; NaN for the assets that it did not have."""
        raise NotImplementedError

    def curves(self, run: str) -> pl.DataFrame:
        raise NotImplementedError

    def model(self, run: str) -> Path:
        """Folder with its last fit, checked against the digests of the record."""
        raise NotImplementedError

    def publish(
        self,
        record: RunRecord,
        panel: Panel,
        forecast: Forecast | None,
        fits: Sequence[FitReport],
        save: Callable[[Path], None] | None = None,
    ) -> RunRecord:
        """Write everything next to its place and rename. The record returns with its list of files."""
        raise NotImplementedError
