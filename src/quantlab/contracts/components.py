"""The other pieces found by module name: sources, readers, features, placebos, steps and commands."""

from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import polars as pl

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import Table, TableReader


class RawFile(Strict):
    name: str
    url: str
    sha256: str | None = None  # None only when the publisher gives a different digest, in `sha1`
    sha1: str | None = None
    revised: bool = False  # the publisher changes it at the same address: another digest is written down, not refused


class SourceCard(Strict):
    name: str
    homepage: str
    license: str
    redistributable: bool
    citation: str
    files: tuple[RawFile, ...]


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """The only public name of a module under `quantlab.sources`."""

    card: SourceCard
    normalize: Callable[[Path], Iterable[tuple[Table, pl.DataFrame]]]  # folder of raw files -> checked tables
    reduce: Callable[[Path, Path], None] | None = None  # verified file -> smaller one that takes its place on disk


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """The only public name of a module under `quantlab.features`.

    `compute` receives the panel without features and returns arrays of its shape. Row t uses rows of the panel up
    to t and table rows available at `panel.closes[t]`.
    """

    compute: Callable[[Panel, TableReader], Mapping[str, Compact]]
    slow: bool = False  # macro and accounts: a delay of one day hardly moves them


@dataclass(frozen=True, slots=True)
class ReaderSpec:
    """The only public name of a module under `quantlab.readers`: `synthetic` first, `store` with the real data."""

    open: Callable[[str, Path], TableReader]  # version and data folder


@dataclass(frozen=True, slots=True)
class PlaceboSpec:
    """The only public name of a module under `quantlab.placebos`: it breaks one modality and keeps everything else.

    A substitute may not know the future either: cutting the panel before or after `apply` gives the same.
    """

    apply: Callable[[Panel, int], Panel]  # panel and seed


class Step(Protocol):
    def __call__(self, forecast: Forecast, panel: Panel) -> Forecast:
        """Correct the forecast at each origin with outcomes that were already known then."""
        ...


@dataclass(frozen=True, slots=True)
class StepSpec[P: Strict]:
    """The only public name of a module under `quantlab.postprocess`."""

    params: type[P]
    create: Callable[[P], Step]

    def build(self, values: Mapping[str, object]) -> Step:
        return self.create(self.params.model_validate(values))


@dataclass(frozen=True, slots=True)
class Command:
    """The only public name of a module under `quantlab.commands`; the module name is what the user types."""

    help: str
    configure: Callable[[ArgumentParser], None]
    run: Callable[[Namespace], int]
