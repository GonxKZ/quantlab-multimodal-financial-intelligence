"""The random walk of the price: nobody knows whether it goes up or down, so the expected return is zero."""

import json
from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Panel, Rows
from quantlab.models.reference._by_asset import said


class Params(Strict):
    pass


class Zero:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.horizons = (1,)

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons = horizons
        return FitReport(parameters=0)

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        return said(origins, self.horizons, mean=np.zeros((len(origins), len(panel.assets), len(self.horizons))))

    def save(self, folder: Path) -> None:
        (folder / "model.json").write_text(json.dumps({"horizons": self.horizons}))


def read(folder: Path, runtime: Runtime) -> Zero:
    model = Zero(Params(), runtime)
    model.horizons = tuple(json.loads((folder / "model.json").read_text())["horizons"])
    return model


SPEC = ModelSpec(
    card=ModelCard(name="zero", family="reference", summary="Expected return of zero: a random walk without drift"),
    params=Params,
    create=Zero,
    read=read,
    smoke=Params(),
)
