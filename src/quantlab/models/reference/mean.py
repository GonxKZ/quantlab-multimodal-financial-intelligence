"""The random walk with drift: the expected return is the average one of the fit window."""

from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Panel, Rows
from quantlab.models.reference._by_asset import Numbers, align, load, said, store


class Params(Strict):
    least_rows: int = 250


class Mean:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)
        self.assets: tuple[str, ...] = ()
        self.daily: Numbers = np.empty(0)  # [N]

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons, self.assets = horizons, panel.assets
        past = panel.returns[window.first : window.last + 1]
        seen = np.isfinite(past)
        enough = seen.sum(0) >= max(self.params.least_rows, 1)
        self.daily = np.where(enough, np.where(seen, past, 0).sum(0) / np.maximum(seen.sum(0), 1), np.nan)
        return FitReport(parameters=int(enough.sum()))

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        ahead = align(self.daily, self.assets, panel)[:, None] * np.asarray(self.horizons)
        return said(origins, self.horizons, mean=np.repeat(ahead[None], len(origins), 0))

    def save(self, folder: Path) -> None:
        document = {"params": self.params.model_dump(), "horizons": self.horizons, "assets": self.assets}
        store(folder, document, {"daily": self.daily})


def read(folder: Path, runtime: Runtime) -> Mean:
    document, arrays = load(folder)
    model = Mean(Params.model_validate(document["params"]), runtime)
    model.horizons, model.assets = tuple(document["horizons"]), tuple(document["assets"])
    model.daily = arrays["daily"]
    return model


SPEC = ModelSpec(
    card=ModelCard(
        name="mean", family="reference", summary="Average return of the fit window: a random walk with drift"
    ),
    params=Params,
    create=Mean,
    read=read,
    smoke=Params(least_rows=60),
)
