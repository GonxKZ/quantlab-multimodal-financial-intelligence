"""Trap: a model that learns the level of the market from every column, also from companies that enter years later."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime
from quantlab.contracts.panel import Panel, Rows
from quantlab.models.reference import ewma


class LearnsFromEveryone(ewma.Ewma):
    level: float = 0.0

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons = horizons
        self.level = float(np.nanmean(panel.variance[window.first : window.last + 1]))
        return FitReport(parameters=1)

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        own = super().predict(panel, origins)
        assert own.variance is not None
        common = (self.level * np.asarray(self.horizons)).astype(np.float32)
        return replace(own, variance=(own.variance + common) / 2)

    def save(self, folder: Path) -> None:
        super().save(folder)
        (folder / "level.json").write_text(json.dumps(self.level))


def read(folder: Path, runtime: Runtime) -> LearnsFromEveryone:
    stored = json.loads((folder / "model.json").read_text())
    model = LearnsFromEveryone(ewma.Params(decay=stored["decay"]), runtime)
    model.horizons, model.level = tuple(stored["horizons"]), json.loads((folder / "level.json").read_text())
    return model


SPEC = ModelSpec(
    card=ModelCard(name="learns_from_everyone", family="reference", summary="Trap: it learns from who is not in yet"),
    params=ewma.Params,
    create=LearnsFromEveryone,
    read=read,
    smoke=ewma.Params(),
)
