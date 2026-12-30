"""The random walk of volatility: the next sessions will move as much as the last ones. It estimates nothing."""

import json
from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Panel, Rows
from quantlab.models.reference._by_asset import said
from quantlab.rolling import trailing


class Params(Strict):
    length: int = 22  # sessions: about a month


class LastValue:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons = horizons
        return FitReport(parameters=0)

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        first = max(int(origins[0]) - self.params.length + 1, 0)
        level = trailing(panel.variance[first : int(origins[-1]) + 1], self.params.length)[origins - first]
        return said(origins, self.horizons, variance=level[..., None] * np.asarray(self.horizons))

    def save(self, folder: Path) -> None:
        (folder / "model.json").write_text(json.dumps({"length": self.params.length, "horizons": self.horizons}))


def read(folder: Path, runtime: Runtime) -> LastValue:
    stored = json.loads((folder / "model.json").read_text())
    model = LastValue(Params(length=stored["length"]), runtime)
    model.horizons = tuple(stored["horizons"])
    return model


SPEC = ModelSpec(
    card=ModelCard(
        name="last_value", family="reference", summary="Average variance of the last month: a random walk of volatility"
    ),
    params=Params,
    create=LastValue,
    read=read,
    smoke=Params(),
)
