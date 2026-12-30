"""Settings of the machine, from the environment, and of each experiment, from a TOML file."""

import hashlib
import json
import re
import tomllib
from copy import deepcopy
from datetime import date
from math import prod
from pathlib import Path
from random import Random
from typing import Final, Literal, Self, cast, get_args

import numpy as np
from pydantic import Field, JsonValue, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from quantlab import sessions
from quantlab.contracts.models import Component, Strict
from quantlab.contracts.panel import HORIZONS, AssetKind, Mask, Panel
from quantlab.contracts.runs import Method, SpanName, Study, WindowName
from quantlab.errors import ConfigError, UnknownNameError

WARMUP: Final = 250 + max(HORIZONS)
NAME: Final = re.compile(r"[a-z0-9][a-z0-9_-]*(\.[a-z0-9][a-z0-9_-]*)*")


class Settings(BaseSettings):
    """`QUANTLAB_DATA`, `QUANTLAB_DEVICE`… Nothing in the code knows where files are."""

    model_config = SettingsConfigDict(env_prefix="QUANTLAB_", extra="forbid", frozen=True)

    configs: Path = Path("configs")
    data: Path = Path("data")
    runs: Path = Path("runs")
    registry: Path = Path("registry")
    weights: Path = Path("weights")
    results: Path = Path("results")  # what goes to Git: tables, the plan and its openings
    device: Literal["cpu", "cuda"] = "cpu"
    threads: int = Field(default=1, ge=1)  # on a busy machine, four made one fit of LightGBM seven times slower
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: SecretStr | None = None
    sec_contact: SecretStr | None = None  # only the direct download from the SEC asks for it; off by default


def environment() -> Settings:
    """The settings of this machine. A variable with a wrong value is a mistake of whoever typed it, not of the code."""
    try:
        return Settings()
    except ValidationError as error:
        wrong = [f"QUANTLAB_{'_'.join(map(str, each['loc'])).upper()}: {each['msg']}" for each in error.errors()]
        raise ConfigError("; ".join(wrong)) from error


class Refit(Strict):
    """How often a model is fitted again and with which past."""

    window: Literal["rolling", "expanding"]
    every: int  # sessions between two fits
    length: int = 1000  # most sessions of a rolling window
    least: int = 500  # fewest sessions of any window


class Schedule(Strict):
    """A policy of fits placed on dates: what the walk-forward receives."""

    first: date  # origins to predict
    last: date
    refit: Refit
    fit_from: date | None = None  # nothing earlier enters a fit


class Span(Strict):
    """A stretch of origins that one walk predicts. All dates are included."""

    panel_from: date  # first session loaded: the longest features look 252 sessions back
    fit_from: date  # nothing earlier enters a fit
    first: date
    last: date
    text_cutoff: date | None = None  # texts go through the encoder that stopped learning on this day


class Window(Strict):
    """Origins that are scored together."""

    first: date
    last: date


class Protocol(Strict):
    """`configs/protocol.toml`: data and periods, fixed before any training and equal for every experiment.

    `A` and `B` validate, `stack` feeds the networks that correct another model, and `test` is sealed. A span starts
    before its scored window because levels and tails need forecasts whose outcome is already known.
    """

    reader: str
    data_version: str
    spans: dict[SpanName, Span]
    scored: dict[WindowName, Window]
    market: str  # symbol of the fund that stands for the whole market
    evaluated_rank: int  # places of the quarterly universe that enter the scores, next to the funds
    left_out: tuple[str, ...]  # symbols of funds that repeat another one

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if set(self.spans) != set(get_args(SpanName)) or set(self.scored) != set(get_args(WindowName)):
            raise ValueError("a protocol has every span and every scored window")
        for name, span in self.spans.items():
            if not span.panel_from <= span.fit_from < span.first < span.last:
                raise ValueError(f"the dates of span {name} are not in order")
            if name != "test" and span.last >= self.sealed_from:
                raise ValueError(f"span {name} reaches the sealed period")
        for name, window in self.scored.items():
            span = self.spans["test" if name in {"1", "2"} else cast("SpanName", name)]
            if not span.first <= window.first < window.last <= span.last:
                raise ValueError(f"scored window {name} is not inside its span")
            if span.text_cutoff and span.text_cutoff >= window.first:
                raise ValueError(f"the text encoder of scored window {name} has read part of it")
        return self

    @property
    def sealed_from(self) -> date:
        return self.spans["test"].first

    def schedule(self, refit: Refit, span: SpanName, first: date | None = None) -> Schedule:
        """A later `first` skips origins that nobody will use: a search starts at the scored window."""
        chosen = self.spans[span]
        start = chosen.first if first is None else max(first, chosen.first)
        return Schedule(first=start, last=chosen.last, refit=refit, fit_from=chosen.fit_from)

    def shortly_before(self, window: WindowName) -> date:
        """First origin that a level needs: 250 outcomes at 21 sessions, known when the window starts."""
        days, _ = sessions.between(self.spans["A"].panel_from, self.scored[window].first)
        day: date = days[-1 - WARMUP].item()
        return day

    def scored_rows(self, panel: Panel, window: WindowName, places: int | None = None) -> Mask:
        """[T, N] what enters the scores: the first places of the universe and the funds, inside the window."""
        fund = np.asarray([kind is AssetKind.ETF for kind in panel.kinds])
        repeated = np.isin(np.asarray(panel.symbols), self.left_out)
        inside = (panel.sessions >= np.datetime64(self.scored[window].first)) & (
            panel.sessions <= np.datetime64(self.scored[window].last)
        )
        placed = np.where(fund, ~repeated, panel.rank <= (places or self.evaluated_rank))
        return panel.members & placed & inside[:, None]


class DataConfig(Strict):
    features: tuple[str, ...] = ()
    texts: tuple[str, ...] = ()  # kinds of text whose vectors enter the panel: filings, headlines
    stacked: dict[str, tuple[str, ...]] = Field(default_factory=dict)  # label -> experiments, averaged as one feature
    placebo: str | None = None
    delay: int = Field(default=0, ge=0)  # sessions that every feature and text arrives late, to see who depended on it


class ExperimentConfig(Strict):
    """One file under `configs/experiments`. Data and dates are not here: they come from the protocol."""

    id: str
    hypothesis: str | None = None
    data: DataConfig = DataConfig()
    model: Component
    refit: Refit
    seeds: dict[SpanName, int] = Field(
        default_factory=dict[SpanName, int]
    )  # how many, from 0; one where it says nothing
    only: WindowName | None = None  # who fits nothing and is scored in one window starts shortly before it
    keep_model: bool = True  # store the last fit, to register it later; forests take hundreds of megabytes

    def seeds_of(self, span: SpanName) -> range:
        """All of them are averaged, and a missing one is an error: nobody chooses a seed."""
        return range(self.seeds.get(span, 1))

    def fingerprint(self, protocol: Protocol, span: SpanName, schedule: Schedule, seed: int) -> str:
        """What decides the numbers of a run, next to what it read. Its name and its purpose do not.

        Only for a model that went through `quantlab.models.settle`: a default that changes in the code is a change too.
        """
        loaded = protocol.spans[span]
        cutoff = loaded.text_cutoff if self.data.texts else None
        return digest(self.data, self.model, schedule, str(loaded.panel_from), str(cutoff), protocol.market, seed)


class SearchConfig(Strict):
    """One file under `configs/search`. Every family gets the same number of trials."""

    base: ExperimentConfig
    space: dict[str, tuple[JsonValue, ...]]  # dotted path inside `model.params` -> values to try
    trials: int = Field(ge=1)
    seed: int = 0
    whole: bool = False  # walk the span from its start, to choose with the level corrected; otherwise, what is scored

    @property
    def id(self) -> str:
        return self.base.id


def expand(search: SearchConfig) -> tuple[ExperimentConfig, ...]:
    """Different random settings, always the same ones for the same file."""
    sizes = [len(values) for values in search.space.values()]
    if search.trials > prod(sizes):
        raise ConfigError(f"{search.base.id}: {search.trials} trials but only {prod(sizes)} combinations")
    drawn = Random(search.seed).sample(range(prod(sizes)), search.trials)  # noqa: S311 - not a secret
    out: list[ExperimentConfig] = []
    for number, rest in enumerate(drawn):
        params, step = deepcopy(search.base.model.params), 1
        for (path, values), size in zip(search.space.items(), sizes, strict=True):
            place = rest // step % size
            step *= size
            *folders, last = path.split(".")
            inner = params
            for folder in folders:
                inner = cast("dict[str, JsonValue]", inner.setdefault(folder, {}))
            inner[last] = values[place]
        model = search.base.model.model_copy(update={"params": params})
        out.append(search.base.model_copy(update={"id": f"{search.base.id}-{number:02d}", "model": model}))
    return tuple(out)


def read[T: Strict](file: Path, kind: type[T]) -> T:
    try:
        return kind.model_validate(tomllib.loads(file.read_text(encoding="utf-8")))
    except OSError as error:
        raise ConfigError(f"{file}: {error.strerror}") from error
    except ValueError as error:  # broken TOML, an unknown field, dates in the wrong order
        raise ConfigError(f"{file}: {error}") from error


def named[T: ExperimentConfig | SearchConfig | Method | Study](folder: Path, name: str, kind: type[T]) -> T:
    """The file that a name stands for: `trees.xgboost` is `trees/xgboost.toml`, and the file has to say so."""
    if not NAME.fullmatch(name):
        raise UnknownNameError(f"'{name}' is not a name: a name is made of small letters, numbers, dashes and dots")
    file = folder.joinpath(*name.split(".")).with_suffix(".toml")
    if not file.is_file():
        there = sorted(".".join(f.relative_to(folder).with_suffix("").parts) for f in folder.rglob("*.toml"))
        raise UnknownNameError(f"'{name}' is not in {folder}; there are: {', '.join(there) or 'none'}")
    found = read(file, kind)
    if found.id != name:
        raise ConfigError(f"{file} says that it is '{found.id}', and its place says '{name}'")
    return found


def digest(*parts: Strict | int | str) -> str:
    """The same settings give the same digest, whatever the order and the comments of the files."""
    plain = [part.model_dump(mode="json") if isinstance(part, Strict) else part for part in parts]
    return hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest()
