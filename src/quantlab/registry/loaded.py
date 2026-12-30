"""A version that speaks: its models in memory, and what the whole method says at any close.

The runs of a version left written what they said. For the sessions that came later, the last fit of each model speaks,
through the same code as in the study: `assemble`, `Forecaster.predict`, `average` and `combine`.
"""

from dataclasses import replace
from datetime import date

import numpy as np
from numpy.typing import NDArray

from quantlab import models, postprocess
from quantlab.assemble import with_forecast
from quantlab.config import DataConfig, digest
from quantlab.contracts.forecasts import FIELDS, Forecast, concatenate
from quantlab.contracts.panel import AssetKind, Panel, Rows
from quantlab.errors import UserError
from quantlab.methods import average, combine, rows
from quantlab.registry.cards import Card, Part
from quantlab.registry.store import Registry
from quantlab.runs import RunStore
from quantlab.walkforward import SAME, SealedPeriodError
from quantlab.workspace import HISTORY, Workspace

REPEATED = 5  # last origins of each run that its model says again before anybody trusts it


class UnknownOriginError(UserError, LookupError):
    """There is nothing to say at that close."""


def load(registry: Registry, name: str, version: int, space: Workspace) -> "Loaded":
    """Check every file of a version and read its models."""
    folder, card = registry.open(name, version)
    return Loaded(RunStore(folder / "parts"), card, space)


class Loaded:
    def __init__(self, runs: RunStore, card: Card, space: Workspace) -> None:
        self.card = card
        self._runs = runs
        self._space = replace(space, protocol=card.protocol)
        self._models = {
            name: [
                models.get(part.experiment.model.name).read(runs.model(run), space.runtime)
                for run in part.runs[card.span]
            ]
            for name, part in card.parts.items()
        }
        for step in (*card.method.part_steps, *card.method.steps):
            postprocess.get(step.name).build(step.params)  # one that is missing is an error now, not in a request

    def forecast(self, last: date) -> tuple[Panel, Forecast]:
        """What the method says at every close up to `last`, and the panel of that day with all that its parts read.

        The panel ends at `last`, so no answer can come from later data.
        """
        self.may_speak(last)
        plain, panels, said = self._everything(last)

        def seeds_of(name: str) -> list[Forecast]:
            first = np.searchsorted(plain.sessions, np.datetime64(self._first(self.card.parts[name])))
            return [rows(said[name], int(first), len(plain.sessions) - 1)]

        read = {name: values for panel in panels.values() for name, values in panel.features.items()}
        return replace(plain, features=read), combine(self.card.method, plain, seeds_of)

    def may_speak(self, origin: date) -> None:
        """An error when the version has nothing to say at a close, or when nobody may ask yet."""
        sealed, begins = self.card.protocol.sealed_from, self._begins()
        if origin >= sealed and self.card.permit_sha256 is None and self._space.permit() is None:
            raise SealedPeriodError(f"origins from {sealed} on wait for a plan that nobody has opened")
        if origin < begins:
            raise UnknownOriginError(f"{self.card.name} {self.card.version} says nothing before {begins}")

    def changed(self) -> tuple[str, ...]:
        """The experiments whose models do not say again what their runs left written, together or one at a time.

        Every digest can be right and the answers be others: with other tables, another library or another processor.
        """
        _, panels, _ = self._everything(self.card.last_origin)
        found: list[str] = []
        for name, part in self.card.parts.items():
            panel = panels[name]
            for run, model in zip(part.runs[self.card.span], self._models[name], strict=True):
                written = self._runs.forecast(run, panel)
                last_fit = np.datetime64(str(self._runs.record(run).fits[-1]["origins_from"]))
                origins = written.origins[panel.sessions[written.origins] >= last_fit][-REPEATED:]
                asked = [(panel, origins), (panel.until(int(origins[0])), origins[:1])]
                if not all(
                    _same(model.predict(seen, few), rows(written, int(few[0]), int(few[-1]))) for seen, few in asked
                ):
                    found.append(name)
        return tuple(dict.fromkeys(found))

    def _everything(self, last: date) -> tuple[Panel, dict[str, Panel], dict[str, Forecast]]:
        """The panel of that day, the one that each experiment reads and all that each one says up to then."""
        shared: dict[str, Panel] = {}  # experiments that read the same data do not assemble it twice
        panels: dict[str, Panel] = {}
        said: dict[str, Forecast] = {}

        def assembled(data: DataConfig) -> Panel:
            if (key := digest(data)) not in shared:
                shared[key] = _fitted_columns(self._space.panel(self.card.span, data, last=last), self.card.assets)
            return shared[key]

        for name, part in self.card.parts.items():
            data = part.experiment.data
            panel = assembled(data.model_copy(update={"stacked": {}}))
            for label, sources in data.stacked.items():
                panel = with_forecast(panel, label, average([said[source] for source in sources]))
            panels[name], said[name] = panel, self._said(name, part, panel)
        return assembled(DataConfig()), panels, said

    def _said(self, name: str, part: Part, panel: Panel) -> Forecast:
        """Average of the seeds: what they left written up to the end of `panel`, and what they say of the rest."""
        end = panel.sessions[-1].item()
        written = [runs for runs in part.runs.values() if self._runs.record(runs[0]).first_origin <= end]
        past = concatenate([average([self._runs.forecast(run, panel) for run in runs]) for runs in written])
        missing: Rows = np.arange(int(past.origins[-1]) + 1, len(panel.sessions))
        if not len(missing):
            return past
        return concatenate([past, average([model.predict(panel, missing) for model in self._models[name]])])

    def _begins(self) -> date:
        """First close where every part speaks."""
        return max(self._first(self.card.parts[name]) for name in self.card.method.parts)

    def _first(self, part: Part) -> date:
        """First origin of the history that the steps read. A part that also feeds another one has older ones."""
        spans = HISTORY[self.card.span] if part.experiment.only is None else (self.card.span,)
        return min(self._runs.record(part.runs[span][0]).first_origin for span in spans)


def _same(one: Forecast, two: Forecast) -> bool:
    pairs = [(getattr(one, name), getattr(two, name)) for name in FIELDS]
    if any((a is None) != (b is None) for a, b in pairs):
        return False
    return all(np.allclose(a, b, rtol=SAME, atol=1e-7, equal_nan=True) for a, b in pairs if a is not None)


def _fitted_columns(panel: Panel, assets: tuple[str, ...]) -> Panel:
    """The panel with the columns of the fit, in its order: a model may keep numbers of each asset by its place.

    Who joined the universe after the fit goes out, because the models know nothing of it. Who had not joined yet is
    there without a single price.
    """
    if panel.assets == assets:
        return panel
    place = {name: column for column, name in enumerate(panel.assets)}
    here = np.asarray([column for column, name in enumerate(assets) if name in place], np.int64)
    there = np.asarray([place[name] for name in assets if name in place], np.int64)

    def move[T: np.generic](values: NDArray[T], nothing: float) -> NDArray[T]:
        out = np.full((len(values), len(assets)), nothing, values.dtype)
        out[:, here] = values[:, there]
        return out

    column = np.full(len(panel.assets), -1)
    column[there] = here
    return replace(
        panel,
        assets=assets,
        symbols=tuple(panel.symbols[place[name]] if name in place else "" for name in assets),
        kinds=tuple(panel.kinds[place[name]] if name in place else AssetKind.STOCK for name in assets),
        market=int(column[panel.market]),
        rank=move(panel.rank, 0),
        variance=move(panel.variance, np.nan),
        returns=move(panel.returns, np.nan),
        overnight=move(panel.overnight, np.nan),
        dollar_volume=move(panel.dollar_volume, np.nan),
        quality=move(panel.quality, 0),
        features={name: move(values, np.nan) for name, values in panel.features.items()},
        documents={
            kind: replace(texts, row=texts.row[keep], column=column[texts.column][keep], vectors=texts.vectors[keep])
            for kind, texts in panel.documents.items()
            for keep in [column[texts.column] >= 0]
        },
    )
