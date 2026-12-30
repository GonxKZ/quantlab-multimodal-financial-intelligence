"""ARIMA(p, 0, q) of the daily return, with a constant: does the last move say anything about the next one?

The order is the one with the lowest AIC. Each candidate is estimated with the regressions of Hannan and Rissanen (1982)
and judged by its exact likelihood; only the chosen one goes through maximum likelihood, which costs much more. A
session without a price is left out, so the series is the one of the sessions that the asset had.
"""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.signal import lfilter
from statsmodels.tsa.arima.estimators import hannan_rissanen, innovations
from statsmodels.tsa.innovations import arma_innovations

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import AssetKind, Panel, Rows
from quantlab.models.reference._by_asset import Numbers, align, load, said, since, store

# `statsmodels` only has types for some of its arguments
_regressions: Callable[..., Any] = cast("Any", hannan_rissanen).hannan_rissanen
_likeliest: Callable[..., Any] = cast("Any", innovations).innovations_mle
_likelihood: Callable[..., float] = cast("Any", arma_innovations).arma_loglike


class Params(Strict):
    most: int = 2  # highest p and q
    places: int = 150  # companies by traded value, next to the funds: more than are scored, because they change places
    least_rows: int = 250


class Arima:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)
        self.assets: tuple[str, ...] = ()
        self.last = np.datetime64("NaT", "D")  # session that `state` already knows
        self.average: Numbers = np.empty(0)  # [N]
        self.weights: Numbers = np.empty(0)  # [N, 2 * most] of the last moves and of the last surprises, latest first
        self.state: Numbers = np.empty(0)  # [N, 2 * most] those moves, without the average, and those surprises

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons, self.assets, self.last = horizons, panel.assets, panel.sessions[window.last]
        funds = np.asarray([kind is AssetKind.ETF for kind in panel.kinds])
        chosen = panel.members[window.last] & (funds | (panel.rank[window.last] <= self.params.places))
        width, most = len(panel.assets), self.params.most
        self.average = np.full(width, np.nan)
        self.weights, self.state = np.full((width, 2 * most), np.nan), np.full((width, 2 * most), np.nan)
        orders: Counter[str] = Counter()
        for n in np.flatnonzero(chosen):
            series = panel.returns[window.first : window.last + 1, n]
            series = series[np.isfinite(series)]
            if len(series) < self.params.least_rows:
                continue
            ar, ma = _estimated(series, most)
            moves = series - series.mean()
            surprises = cast("Numbers", lfilter(np.r_[1, -ar], np.r_[1, ma], moves))
            self.average[n] = series.mean()
            self.weights[n] = np.r_[ar, np.zeros(most - len(ar)), ma, np.zeros(most - len(ma))]
            self.state[n] = np.r_[moves[-most:][::-1], surprises[-most:][::-1]]
            orders[f"{len(ar)},{len(ma)}"] += 1
        used = sum((1 + sum(map(int, order.split(",")))) * count for order, count in orders.items())
        return FitReport(parameters=used, details={"orders": dict(orders.most_common())})

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        last = since(panel, self.last, origins)
        average, weights, first = (
            align(values, self.assets, panel) for values in (self.average, self.weights, self.state)
        )
        path = [first]
        for today in panel.returns[last + 1 : origins[-1] + 1]:
            move = today - average
            after = _after(path[-1], move, move - (weights * path[-1]).sum(-1))
            path.append(np.where(np.isfinite(today)[:, None], after, path[-1]))
        state, total = np.stack(path)[origins - last], np.zeros((len(origins), len(panel.assets)))
        sums: dict[int, Numbers] = {}
        for ahead in range(1, max(self.horizons) + 1):
            move = (weights * state).sum(-1)
            sums[ahead] = total = total + average + move
            state = _after(state, move, np.zeros_like(move))
        return said(origins, self.horizons, mean=np.stack([sums[h] for h in self.horizons], -1))

    def save(self, folder: Path) -> None:
        document = {
            "params": self.params.model_dump(),
            "horizons": self.horizons,
            "assets": self.assets,
            "last": str(self.last),
        }
        store(folder, document, {"average": self.average, "weights": self.weights, "state": self.state})


def _after(state: Numbers, move: Numbers, surprise: Numbers) -> Numbers:
    """The same state one session later: the newest move and the newest surprise push the oldest ones out."""
    most = state.shape[-1] // 2
    parts = [move[..., None], state[..., : most - 1], surprise[..., None], state[..., most:-1]]
    return np.concatenate(parts, -1)


def _estimated(series: Numbers, most: int) -> tuple[Numbers, Numbers]:
    """Weights of the past moves and of the past surprises, with the order that explains the series best."""
    nothing: Numbers = np.empty(0)
    if np.ptp(series) == 0:
        return nothing, nothing
    z = (series - series.mean()) / series.std()
    best = (-2 * _likelihood(z, nothing, nothing, 1.0), 0, 0)
    for p in range(most + 1):
        for q in range(most + 1):
            if p == q == 0:
                continue
            guess = _regressions(z, ar_order=p, ma_order=q, demean=False).parameters
            if guess.is_stationary and guess.is_invertible:
                value = _likelihood(z, guess.ar_params, guess.ma_params, guess.sigma2)
                best = min(best, (2 * (p + q - value), p, q))
    _, p, q = best
    if p == q == 0:
        return nothing, nothing
    found = _likeliest(z, order=(p, 0, q), demean=False).parameters
    return np.asarray(found.ar_params, np.float64), np.asarray(found.ma_params, np.float64)


def read(folder: Path, runtime: Runtime) -> Arima:
    document, arrays = load(folder)
    model = Arima(Params.model_validate(document["params"]), runtime)
    model.horizons, model.assets = tuple(document["horizons"]), tuple(document["assets"])
    model.last = np.datetime64(document["last"], "D")
    model.average, model.weights, model.state = arrays["average"], arrays["weights"], arrays["state"]
    return model


SPEC = ModelSpec(
    card=ModelCard(
        name="arima",
        family="reference",
        summary="ARMA(p, q) of the daily return with a constant, p and q up to 2, one per asset",
        sources=("https://doi.org/10.1093/biomet/69.1.81", "https://doi.org/10.1007/978-3-319-29854-2"),
    ),
    params=Params,
    create=Arima,
    read=read,
    smoke=Params(most=1, places=2, least_rows=60),
)
