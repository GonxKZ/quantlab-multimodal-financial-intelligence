"""What a version says about itself: enough to serve it without the settings of whoever trained it."""

from datetime import date, datetime
from typing import Literal

from quantlab.config import ExperimentConfig, Protocol
from quantlab.contracts.models import ModelCard, Strict
from quantlab.contracts.runs import Method, SpanName


class Part(Strict):
    """One experiment of a version."""

    experiment: ExperimentConfig  # with every default written out
    model: ModelCard
    runs: dict[SpanName, tuple[str, ...]]  # one per seed; the ones of the last span keep the weights
    fitted_to: date  # last session that the last fit saw


class Card(Strict):
    schema_version: Literal[1] = 1
    name: str
    version: int
    created_at: datetime
    by: str
    method: Method
    parts: dict[str, Part]  # who feeds another one goes before it
    span: SpanName
    protocol: Protocol  # of the day when it was trained: the one of today may have other dates
    assets: tuple[str, ...]  # columns that the models were fitted on, in their order
    data_version: str
    truth: str
    last_origin: date  # last forecast that its runs left written: the ones after it come from the last fit
    permit_sha256: str | None  # plan that opened the test period, when its runs entered it
    metrics: dict[str, float]  # of the whole method in the scored window; empty in the test period

    @property
    def barred(self) -> tuple[str, ...]:
        """The experiments whose licence does not let anybody serve the version, the ones that feed others included."""
        return tuple(name for name, part in self.parts.items() if not part.model.servable)
