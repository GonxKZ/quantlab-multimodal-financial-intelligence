"""Heterogeneous autoregression in levels (Corsi, 2009): one regression per asset and horizon.

Least squares give the few most violent days nearly all the weight, and a combination of averages can fall below any
variance ever seen. The answer is kept inside the range of the fit window, and even so it is a weak reference.
"""

from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Panel, Rows, future_variance
from quantlab.models.reference._by_asset import Numbers, align, load, lowest, said, store
from quantlab.models.reference._regression import least_squares, usable
from quantlab.rolling import trailing


class Params(Strict):
    averages: tuple[int, ...] = (1, 5, 22)
    floor_quantile: float = 0.01  # of the positive variances of the window: no forecast goes below
    least_rows: int = 250


class Har:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)
        self.assets: tuple[str, ...] = ()
        self.beta: Numbers = np.empty(0)  # [N, H, K], of the average daily variance over the horizon
        self.bounds: Numbers = np.empty(0)  # [N, H, 2]

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons, self.assets = horizons, panel.assets
        rows = slice(window.first, window.last + 1)
        floor = lowest(panel.variance[rows], self.params.floor_quantile)
        inputs = np.swapaxes(self._inputs(panel, window.first, window.last), 0, 1)
        fits = [
            self._regression(inputs, np.maximum(future_variance(panel, h).value[rows] / h, floor).T) for h in horizons
        ]
        self.beta = np.stack([beta for beta, _ in fits], 1)
        self.bounds = np.stack([bounds for _, bounds in fits], 1)
        return FitReport(parameters=int(np.isfinite(self.beta).sum()))

    def _regression(self, inputs: Numbers, outcome: Numbers) -> tuple[Numbers, Numbers]:
        """[N, K] coefficients and [N, 2] the range seen. Everything is divided by the average variance of the asset."""
        x, y, use = usable(inputs, outcome)
        size = np.where(use.any(1), y.sum(1) / np.maximum(use.sum(1), 1), 1.0)
        x[..., 1:] /= size[:, None, None]
        beta = least_squares(x, y / size[:, None])
        beta[:, 0] *= size
        bounds = np.stack([np.where(use, y, np.inf).min(1), np.where(use, y, -np.inf).max(1)], 1)
        enough = (use.sum(1) >= self.params.least_rows)[:, None]
        return np.where(enough, beta, np.nan), np.where(enough, bounds, np.nan)

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        beta, bounds = align(self.beta, self.assets, panel), align(self.bounds, self.assets, panel)
        first = int(origins[0])
        inputs = self._inputs(panel, first, int(origins[-1]))[origins - first]
        daily = np.clip(np.einsum("onk,nhk->onh", inputs, beta), bounds[..., 0], bounds[..., 1])
        return said(origins, self.horizons, variance=daily * np.asarray(self.horizons))

    def _inputs(self, panel: Panel, first: int, last: int) -> Numbers:
        """[T, N, K] for the rows from `first` to `last`: a constant and each trailing average."""
        start = max(first - max(self.params.averages) + 1, 0)
        daily = panel.variance[start : last + 1]
        parts = [np.ones_like(daily), *(trailing(daily, k) for k in self.params.averages)]
        return np.stack(parts, -1)[first - start :]

    def save(self, folder: Path) -> None:
        document = {"params": self.params.model_dump(), "horizons": self.horizons, "assets": self.assets}
        store(folder, document, {"beta": self.beta, "bounds": self.bounds})


def read(folder: Path, runtime: Runtime) -> Har:
    document, arrays = load(folder)
    model = Har(Params.model_validate(document["params"]), runtime)
    model.horizons, model.assets = tuple(document["horizons"]), tuple(document["assets"])
    model.beta, model.bounds = arrays["beta"], arrays["bounds"]
    return model


SPEC = ModelSpec(
    card=ModelCard(
        name="har",
        family="reference",
        summary="Regression of the variance on its averages over 1, 5 and 22 sessions, one per asset",
        sources=(
            "https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf",
        ),
    ),
    params=Params,
    create=Har,
    read=read,
    smoke=Params(least_rows=60),
)
