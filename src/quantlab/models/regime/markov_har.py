"""Two Log-HAR regressions for each asset, and a hidden Markov chain that says how much of each one applies today.

The chain comes from the regression of the next session, by maximum likelihood. For longer horizons each state has its
own regression, weighted by how likely that state was. A forecast mixes both states with the probability that the chain
gives them before the session comes: only the past decides it.
"""

from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Matrix, Panel, Rows, future_variance
from quantlab.models.reference._by_asset import Numbers, align, load, lowest, said, since, store
from quantlab.models.reference._regression import Cube, least_squares, usable
from quantlab.models.regime._chain import Chain, estimate, walk
from quantlab.rolling import trailing


class Params(Strict):
    averages: tuple[int, ...] = (1, 5, 22)
    floor_quantile: float = 0.01  # of the positive variances of the window
    least_rows: int = 500


class MarkovHar:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)
        self.assets: tuple[str, ...] = ()
        self.last = np.datetime64("NaT", "D")  # session that `state` already knows
        self.chain = Chain(np.empty((0, 2, 0)), np.empty((0, 2)), np.empty((0, 2)))
        self.state: Numbers = np.empty(0)  # [N] probability of the agitated state in the session after `last`
        self.beta: Numbers = np.empty(0)  # [N, H, 2, K + 1]; the last column is s^2 / 2
        self.bounds: Numbers = np.empty(0)  # [N, H, 2]
        self.floor: Numbers = np.empty(0)  # [N]

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons, self.assets, self.last = horizons, panel.assets, panel.sessions[window.last]
        self.floor = lowest(panel.variance[window.first : window.last + 1], self.params.floor_quantile)
        x = self._inputs(panel, self.floor, window.first, window.last)
        targets = {h: self._outcome(panel, self.floor, h, window.first, window.last) for h in {1, *horizons}}
        self.chain, _, late = estimate(x, targets[1])
        self.state = walk(self.chain, x, targets[1]).before[:, -1]
        fits = [self._regressions(x, targets[h], late) for h in horizons]
        self.beta = np.stack([beta for beta, _ in fits], 1)
        self.bounds = np.stack([bounds for _, bounds in fits], 1)
        fitted = int(np.isfinite(self.state * self.beta[:, 0, 0, 0]).sum())
        return FitReport(parameters=fitted * (self.beta[0].size + 2), details={"assets": fitted})

    def _regressions(self, inputs: Cube, target: Matrix, late: Matrix) -> tuple[Numbers, Numbers]:
        """[N, 2, K + 1] for each state, with half of its residual variance last, and [N, 2] the range seen."""
        x, y, use = usable(inputs, target)
        states: list[Numbers] = []
        for share in (1 - late, late):
            weight = np.where(use, share + 1e-6, 0)
            beta = least_squares(x, y, weight)
            error = (y - (x @ beta[..., None])[..., 0]) ** 2
            states.append(np.c_[beta, (weight * error).sum(1) / np.maximum(weight.sum(1), 1e-300) / 2])
        bounds = np.stack([np.where(use, y, np.inf).min(1), np.where(use, y, -np.inf).max(1)], 1)
        enough = use.sum(1) >= self.params.least_rows
        return np.where(enough[:, None, None], np.stack(states, 1), np.nan), np.where(enough[:, None], bounds, np.nan)

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        last, end = since(panel, self.last, origins), int(origins[-1])
        beta, bounds, floor, state = (
            align(values, self.assets, panel) for values in (self.beta, self.bounds, self.floor, self.state)
        )
        chain = Chain(
            *(align(part, self.assets, panel) for part in (self.chain.beta, self.chain.spread, self.chain.stay))
        )
        x = self._inputs(panel, floor, last, end)
        agitated = walk(chain, x, self._outcome(panel, floor, 1, last, end), state).before[:, origins - last].T
        log = np.einsum("nok,nhsk->onhs", x[:, origins - last], beta[..., :-1]) + beta[..., -1]
        each = np.exp(np.clip(log, bounds[..., :1], bounds[..., 1:]))
        share = np.stack([1 - agitated, agitated], -1)[:, :, None]
        return said(origins, self.horizons, variance=(share * each).sum(-1))

    def _inputs(self, panel: Panel, floor: Numbers, first: int, last: int) -> Cube:
        """[N, T, K] for the rows from `first` to `last`: a constant and the logarithm of each trailing average."""
        start = max(first - max(self.params.averages) + 1, 0)
        daily = panel.variance[start : last + 1]
        parts = [np.log(np.maximum(trailing(daily, k), floor)) for k in self.params.averages]
        return np.swapaxes(np.stack([np.ones_like(daily), *parts], -1)[first - start :], 0, 1)

    def _outcome(self, panel: Panel, floor: Numbers, horizon: int, first: int, last: int) -> Matrix:
        """[N, T] logarithm of what came after each row, where the panel already knows it."""
        return np.log(np.maximum(future_variance(panel, horizon).value[first : last + 1], floor * horizon)).T

    def save(self, folder: Path) -> None:
        document = {
            "params": self.params.model_dump(),
            "horizons": self.horizons,
            "assets": self.assets,
            "last": str(self.last),
        }
        arrays = {
            "chain_beta": self.chain.beta,
            "chain_spread": self.chain.spread,
            "chain_stay": self.chain.stay,
            "state": self.state,
            "beta": self.beta,
            "bounds": self.bounds,
            "floor": self.floor,
        }
        store(folder, document, arrays)


def read(folder: Path, runtime: Runtime) -> MarkovHar:
    document, arrays = load(folder)
    model = MarkovHar(Params.model_validate(document["params"]), runtime)
    model.horizons, model.assets = tuple(document["horizons"]), tuple(document["assets"])
    model.last = np.datetime64(document["last"], "D")
    model.chain = Chain(arrays["chain_beta"], arrays["chain_spread"], arrays["chain_stay"])
    model.state, model.beta = arrays["state"], arrays["beta"]
    model.bounds, model.floor = arrays["bounds"], arrays["floor"]
    return model


SPEC = ModelSpec(
    card=ModelCard(
        name="markov_har",
        family="regime",
        summary="Two Log-HAR regressions per asset, mixed with the filtered probability of an agitated market",
        sources=("https://doi.org/10.2307/1912559", "https://doi.org/10.1016/0304-4076(94)90036-1"),
    ),
    params=Params,
    create=MarkovHar,
    read=read,
    smoke=Params(least_rows=60),
)
