"""From a question to an answer, with no web in between: the API and `quantlab forecast` both come here."""

import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from threading import BoundedSemaphore, Lock

import numpy as np
import polars as pl

from quantlab import sessions
from quantlab.contracts.forecasts import ALPHAS, LEVELS, Forecast
from quantlab.contracts.panel import HORIZONS, Compact
from quantlab.contracts.tables import Table, TableReader
from quantlab.errors import ConfigError, UserError
from quantlab.methods import rows
from quantlab.monitoring.arrival import Fault, faults, symbols
from quantlab.monitoring.rules import Rules
from quantlab.registry.cards import Card
from quantlab.registry.loaded import Loaded
from quantlab.registry.promotion import allowed
from quantlab.registry.store import CHAMPION, Registry
from quantlab.runs import RunStore
from quantlab.serving.contract import Ahead, Answer, AtLevel, Data, Ingredient, Notice, Question, Served, Shelf, Version
from quantlab.serving.settings import Limits
from quantlab.workspace import Workspace

type Stamp = tuple[tuple[str, int, int, int], ...]


class NoDataError(UserError, LookupError):
    """There is no price to say anything from."""


class BrokenDataError(UserError, ValueError):
    """There are prices and they are not right, so nothing is said until somebody looks at them."""

    def __init__(self, found: Sequence[Fault]) -> None:
        super().__init__("; ".join(fault.detail for fault in found))
        self.faults = tuple(found)


class BusyError(UserError):
    """Another forecast is being calculated."""

    def __init__(self, seconds: int) -> None:
        super().__init__(f"another forecast is being calculated: ask again in {seconds} s")
        self.seconds = seconds


@dataclass(frozen=True, slots=True)
class Said:
    """What a version says at one close of the assets that traded in the universe on that day."""

    assets: dict[str, tuple[str, int]]  # symbol of that day -> identifier and column
    strangers: frozenset[str]  # symbols that entered the universe after the version was fitted
    forecast: Forecast  # of that close and no other


class Service:
    def __init__(self, space: Workspace, registry: Registry, rules: Rules, limits: Limits) -> None:
        self.registry = registry
        self._space, self._rules, self._limits = space, rules, limits
        self._until = _last_close(space.tables, space.protocol.market)
        self._slot = BoundedSemaphore()  # one calculation at a time: a model promises nothing about two at once
        self._took = 1.0  # seconds of the last one
        self._lock = Lock()  # of the two memories
        self._versions: OrderedDict[tuple[str, int], tuple[Stamp, Loaded]] = OrderedDict()
        self._said: OrderedDict[tuple[str, int, date], Said] = OrderedDict()

    def answer(self, question: Question) -> Answer:
        name, version = self.registry.find(question.model)
        card, said = self._at(name, version, question.origin)
        if question.asset in said.strangers:
            raise NoDataError(
                f"{name} {version} was fitted before {question.asset} was in the data: it needs a new one"
            )
        if question.asset not in said.assets:
            raise NoDataError(f"{question.asset} did not trade in the universe on {question.origin}")
        asset, column = said.assets[question.asset]
        return Answer(
            model=Served(name=name, version=version),
            asset=question.asset,
            asset_id=asset,
            origin=question.origin,
            data=Data(version=self._space.tables.version, until=self._until),
            forecasts=tuple(_ahead(said.forecast, column, horizon, question.levels) for horizon in question.horizons),
            warnings=self._notices(card, question.origin),
        )

    @property
    def until(self) -> datetime:
        """Last close that there is in the data."""
        return self._until

    def problems(self) -> dict[str, str]:
        """Why each champion cannot answer. Empty when all of them are in memory, with every byte checked."""
        found: dict[str, str] = {}
        champions = 0
        for name in self.registry.names():
            try:
                version = self.registry.aliases(name).get(CHAMPION)
                if version is not None:
                    champions += 1
                    self._version(name, version)
            except UserError as error:
                found[name] = str(error)
        return found if champions or found else {"registry": "nobody has said which version is the champion"}

    def shelves(self) -> tuple[Shelf, ...]:
        return tuple(self.shelf(name) for name in self.registry.names())

    def shelf(self, name: str) -> Shelf:
        registry = self.registry
        found: list[Version] = []
        for version in registry.versions(name):
            card = registry.card(name, version)
            parts = {
                part: Ingredient(
                    model=each.experiment.model.name,
                    license=each.model.license,
                    servable=each.model.servable,
                    fitted_to=each.fitted_to,
                )
                for part, each in card.parts.items()
            }
            shown = card.model_dump(include=set(Version.model_fields) - {"parts"})
            found.append(Version.model_validate({**shown, "parts": parts, "review": registry.review(name, version)}))
        if not found:
            registry.find(name)  # it says why
        return Shelf(name=name, aliases=registry.aliases(name), versions=tuple(found), history=registry.log(name))

    def _at(self, name: str, version: int, origin: date) -> tuple[Card, Said]:
        """From memory, or calculated now if it is the turn of this request."""
        key = (name, version, origin)
        loaded = self._kept(name, version)
        if loaded and (said := self._remembered(key)):
            return loaded.card, said
        if not self._slot.acquire(timeout=self._limits.wait):
            raise BusyError(math.ceil(self._took))
        try:
            clock = time.perf_counter()
            loaded = self._kept(name, version) or self._read(name, version)
            said = self._remembered(key)  # whoever had the turn before may have asked for the same
            if said is None:
                said = self._calculate(loaded, origin)
                with self._lock:
                    self._said[key] = said
                    while len(self._said) > self._limits.closes:
                        self._said.popitem(last=False)
                self._took = time.perf_counter() - clock
        finally:
            self._slot.release()
        return loaded.card, said

    def _remembered(self, key: tuple[str, int, date]) -> Said | None:
        with self._lock:
            if key in self._said:
                self._said.move_to_end(key)
            return self._said.get(key)

    def _version(self, name: str, version: int) -> Loaded:
        if loaded := self._kept(name, version):
            return loaded
        with self._slot:
            return self._kept(name, version) or self._read(name, version)

    def _kept(self, name: str, version: int) -> Loaded | None:
        """The one in memory, while nobody has written in its folder."""
        with self._lock:
            stamp, loaded = self._versions.get((name, version), (None, None))
            if loaded:
                self._versions.move_to_end((name, version))
        return loaded if stamp == self.registry.stamp(name, version) else None

    def _read(self, name: str, version: int) -> Loaded:
        """Check every byte of a version and put its models in memory. What it said before is forgotten."""
        with self._lock:
            self._versions.pop((name, version), None)
            for key in [key for key in self._said if key[:2] == (name, version)]:
                del self._said[key]
        stamp = self.registry.stamp(name, version)
        folder, card = self.registry.open(name, version)
        allowed(card)
        loaded = Loaded(RunStore(folder / "parts"), card, self._space)
        with self._lock:
            self._versions[name, version] = stamp, loaded
            while len(self._versions) > self._limits.versions:
                self._versions.popitem(last=False)
        return loaded

    def _calculate(self, loaded: Loaded, origin: date) -> Said:
        loaded.may_speak(origin)
        tables, market = self._space.tables, loaded.card.protocol.market
        if not sessions.FIRST <= origin <= sessions.LAST or not len(sessions.between(origin, origin)[0]):
            raise NoDataError(f"the exchange does not open on {origin}")
        if found := faults(tables, market, origin, self._rules.arrival):
            if any(fault.kind == "late" for fault in found):
                raise NoDataError(next(fault.detail for fault in found if fault.kind == "late"))
            raise BrokenDataError(found)
        panel, forecast = loaded.forecast(origin)
        last = len(panel.sessions) - 1
        traded = panel.members[last] & np.isfinite(panel.dollar_volume[last])
        said = rows(forecast, last, last)
        given = [values for values in (said.variance, said.quantiles) if values is not None]
        known = np.any([np.isfinite(values[0]).reshape(len(traded), -1).any(1) for values in given], axis=0)
        place = {name: column for column, name in enumerate(panel.assets) if (traded & known)[column]}
        there = {symbol: (asset, place[asset]) for symbol, asset in symbols(tables, origin).items() if asset in place}
        return Said(there, said)

    def _notices(self, card: Card, origin: date) -> tuple[Notice, ...]:
        found: list[Notice] = []
        if review := self.registry.review(card.name, card.version):
            found.append(Notice(kind="review", detail=f"{review.reason}. Nobody has decided yet what to do"))
        for name, part in card.parts.items():
            passed = len(sessions.between(part.fitted_to, max(origin, part.fitted_to))[0]) - 1
            every = part.experiment.refit.every
            # in the study a fit speaks for `every` sessions, and it cannot see the longest horizon before them
            if part.parameters and passed > every + max(HORIZONS):
                detail = f"{name} was fitted {passed} sessions ago, and the study did it again every {every}"
                found.append(Notice(kind="old_fit", detail=detail))
        return tuple(found)


def _last_close(tables: TableReader, market: str) -> datetime:
    """The last close that there is in the tables."""
    days, closes = sessions.between(sessions.FIRST, sessions.LAST)
    bars = tables.scan(Table.DAILY_BAR, sessions.instant(closes[-1]))
    last: date | None = bars.select(pl.col("session").max()).collect().item()
    if last is None:
        raise ConfigError(f"the data {tables.version} have no prices")
    return sessions.instant(closes[np.searchsorted(days, np.datetime64(last))])


def _ahead(said: Forecast, column: int, horizon: int, levels: Sequence[float]) -> Ahead:
    if horizon not in said.horizons:
        raise NoDataError(f"this version says nothing at {horizon} sessions")
    h = said.horizons.index(horizon)

    def at(values: Compact | None, known: Sequence[float], wanted: Sequence[float]) -> tuple[AtLevel, ...]:
        if values is None:
            return ()
        return tuple(AtLevel(level=level, value=_number(values[0, column, h, known.index(level)])) for level in wanted)

    return Ahead(
        horizon=horizon,
        variance=None if said.variance is None else _number(said.variance[0, column, h]),
        quantiles=at(said.quantiles, LEVELS, levels),
        shortfall=at(said.shortfall, ALPHAS, ALPHAS),
    )


def _number(value: np.floating) -> float | None:
    """JSON has no way to write a number that is missing."""
    return float(value) if np.isfinite(value) else None
