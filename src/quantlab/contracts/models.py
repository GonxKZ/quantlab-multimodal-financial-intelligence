"""What a model has to offer so that the walk-forward, the registry and the service can use it."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.panel import Panel, Rows

Precision = Literal["float32", "float64", "float16", "bfloat16"]


class Strict(BaseModel):
    """Base of every validated document: unknown fields are errors and nothing changes after reading it."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Component(Strict):
    """A component by name, with the settings that its own class of parameters will validate."""

    name: str
    params: dict[str, JsonValue] = Field(default_factory=dict)


class CleanFrom(Strict):
    """Dates of pretrained weights. An unknown date counts as exposed, not as clean."""

    declared: date | None  # last date of the sources that the authors declare
    published: date | None  # day when these exact numbers were first uploaded
    synthetic: bool = False  # trained on synthetic series only

    def level(self, session: date) -> Cleanliness:
        if self.synthetic:
            return Cleanliness.BUILT
        if self.published and session > self.published:
            return Cleanliness.PUBLISHED
        if self.declared and session > self.declared:
            return Cleanliness.DECLARED
        return Cleanliness.EXPOSED


class ModelCard(Strict):
    name: str
    family: Literal["reference", "regime", "tree", "neural", "fusion", "pretrained"]
    summary: str
    license: str = "MIT"
    servable: bool = True
    clean_from: CleanFrom | None = None  # None: fitted here, on data before each origin
    sources: tuple[str, ...] = ()  # papers and pages that define the method


@dataclass(frozen=True, slots=True)
class Runtime:
    """What the machine offers. It never changes a result beyond numerical precision."""

    device: Literal["cpu", "cuda"] = "cpu"
    threads: int = 1
    weights: Path | None = None  # folder with pretrained weights


@dataclass(frozen=True, slots=True)
class FitWindow:
    """Origins used to fit, as rows of the panel. Labels that are not known yet are NaN and are left out."""

    first: int
    last: int


@dataclass(frozen=True, slots=True)
class FitReport:
    parameters: int  # values estimated from data, all assets together
    details: Mapping[str, JsonValue] = field(default_factory=dict[str, JsonValue])  # optimiser, epochs, chosen order…
    curves: Mapping[str, tuple[float, ...]] = field(default_factory=dict[str, tuple[float, ...]])
    precision: Precision = "float64"  # of the numbers that it works with
    deterministic: bool = True  # the same seed gives the same bits; a graphics card does not promise it


class Forecaster(Protocol):
    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        """The last row of `panel` is the moment of fitting: there is nothing later to look at."""
        ...

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        """Row t of the answer uses rows up to t. The contract tests cut the panel at t and expect the same numbers."""
        ...

    def save(self, folder: Path) -> None:
        """Write weights and settings in formats that do not run code when they are read."""
        ...


@dataclass(frozen=True, slots=True)
class ModelSpec[P: Strict]:
    """The only public name of a module under `quantlab.models`."""

    card: ModelCard
    params: type[P]
    create: Callable[[P, Runtime], Forecaster]
    read: Callable[[Path, Runtime], Forecaster]
    smoke: P  # smallest settings that still train; the contract tests use them

    def build(self, values: Mapping[str, object], runtime: Runtime) -> Forecaster:
        return self.create(self.params.model_validate(values), runtime)
