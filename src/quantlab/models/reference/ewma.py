"""Exponentially weighted average of past daily variances. It estimates nothing."""

import json
from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Panel, Rows
from quantlab.rolling import smooth


class Params(Strict):
    decay: float = 0.94


class Ewma:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons = horizons
        return FitReport(parameters=0)

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        level = smooth(panel.variance, self.params.decay)[origins]
        variance = (level[..., None] * np.asarray(self.horizons)).astype(np.float32)
        clean = np.full(len(origins), Cleanliness.BUILT.value)
        return Forecast(origins=origins, horizons=self.horizons, cleanliness=clean, variance=variance)

    def save(self, folder: Path) -> None:
        (folder / "model.json").write_text(json.dumps({"decay": self.params.decay, "horizons": self.horizons}))


def read(folder: Path, runtime: Runtime) -> Ewma:
    stored = json.loads((folder / "model.json").read_text())
    model = Ewma(Params(decay=stored["decay"]), runtime)
    model.horizons = tuple(stored["horizons"])
    return model


SPEC = ModelSpec(
    card=ModelCard(name="ewma", family="reference", summary="Exponentially weighted average of daily variances"),
    params=Params,
    create=Ewma,
    read=read,
    smoke=Params(),
)
