"""Heterogeneous autoregression in logarithms (Corsi, 2009): one regression per asset and horizon.

The answer goes back from logarithms with exp(m + s^2 / 2) and is kept inside the range seen while fitting.
"""

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Matrix, Panel, Rows, future_variance
from quantlab.rolling import trailing


class Params(Strict):
    averages: tuple[int, ...] = (1, 5, 22)
    floor_quantile: float = 0.01  # of the positive variances of the window: a variance can be zero
    least_rows: int = 250


class LogHar:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)
        self.beta: NDArray[np.float64] = np.empty(0)  # [N, H, K]; the last column is s^2 / 2
        self.floor: NDArray[np.float64] = np.empty(0)  # [N]
        self.bounds: NDArray[np.float64] = np.empty(0)  # [N, H, 2]

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons = horizons
        rows = slice(window.first, window.last + 1)
        past = np.where(panel.variance[rows] > 0, panel.variance[rows], np.nan)
        with np.errstate(all="ignore"):
            self.floor = _quantile(past, self.params.floor_quantile)
        start = max(window.first - max(self.params.averages) + 1, 0)
        inputs = self._inputs(panel.variance[start : window.last + 1])[window.first - start :]
        fits = [
            _least_squares(
                inputs,
                np.log(np.maximum(future_variance(panel, horizon).value[rows], self.floor * horizon)),
                self.params.least_rows,
            )
            for horizon in horizons
        ]
        self.beta = np.stack([beta for beta, _ in fits], 1)
        self.bounds = np.stack([bounds for _, bounds in fits], 1)
        return FitReport(parameters=int(np.isfinite(self.beta).sum()))

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        reach = max(self.params.averages)
        first = max(int(origins[0]) - reach + 1, 0)
        inputs = self._inputs(panel.variance[first : int(origins[-1]) + 1])[origins - first]
        log = np.einsum("onk,nhk->onh", inputs, self.beta[..., :-1]) + self.beta[..., -1]
        variance = np.exp(np.clip(log, self.bounds[..., 0], self.bounds[..., 1])).astype(np.float32)
        clean = np.full(len(origins), Cleanliness.BUILT.value)
        return Forecast(origins=origins, horizons=self.horizons, cleanliness=clean, variance=variance)

    def _inputs(self, daily: Matrix) -> NDArray[np.float64]:
        """[T, N, K]: a constant and the logarithm of each trailing average; NaN until there are enough days."""
        parts = [np.ones_like(daily)] + [
            np.log(np.maximum(trailing(daily, k), self.floor)) for k in self.params.averages
        ]
        return np.stack(parts, -1)

    def save(self, folder: Path) -> None:
        np.savez(folder / "model.npz", allow_pickle=False, beta=self.beta, floor=self.floor, bounds=self.bounds)
        (folder / "model.json").write_text(json.dumps({"params": self.params.model_dump(), "horizons": self.horizons}))


def _least_squares(
    inputs: NDArray[np.float64], target: Matrix, least_rows: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """One regression per asset, all at once: [N, K + 1] with half of the residual variance last, and the range seen."""
    use = np.isfinite(target) & np.isfinite(inputs).all(-1)
    x = np.where(use[..., None], inputs, 0.0)
    y = np.where(use, target, 0.0)
    count = use.sum(0)
    enough = count >= least_rows
    square = np.einsum("tnk,tnj->nkj", x, x)
    # the pseudo-inverse, because an asset whose variance never changes has the same number in every column
    inverse = np.asarray(np.linalg.pinv(square, rcond=1e-12, hermitian=True), np.float64)
    beta = np.asarray(np.einsum("nkj,tnj,tn->nk", inverse, x, y, optimize=True), np.float64)
    spread = ((y - np.einsum("tnk,nk->tn", x, beta)) ** 2).sum(0) / np.maximum(count, 1)
    low = np.where(use, target, np.inf).min(0)
    high = np.where(use, target, -np.inf).max(0)
    out = np.concatenate([beta, spread[:, None] / 2], 1)
    return np.where(enough[:, None], out, np.nan), np.where(enough[:, None], np.stack([low, high], 1), np.nan)


def _quantile(past: Matrix, level: float) -> NDArray[np.float64]:
    return np.asarray(np.nanquantile(np.where(np.isfinite(past).any(0), past, 1e-8), level, axis=0), np.float64)


def read(folder: Path, runtime: Runtime) -> LogHar:
    stored = json.loads((folder / "model.json").read_text())
    model = LogHar(Params.model_validate(stored["params"]), runtime)
    model.horizons = tuple(stored["horizons"])
    with np.load(folder / "model.npz", allow_pickle=False) as arrays:
        model.beta, model.floor, model.bounds = arrays["beta"], arrays["floor"], arrays["bounds"]
    return model


SPEC = ModelSpec(
    card=ModelCard(
        name="log_har",
        family="reference",
        summary="Regression of the log variance on its averages over 1, 5 and 22 sessions, one per asset",
        sources=(
            "https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf",
        ),
    ),
    params=Params,
    create=LogHar,
    read=read,
    smoke=Params(least_rows=60),
)
