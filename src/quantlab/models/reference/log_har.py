"""Heterogeneous autoregression in logarithms (Corsi, 2009): one regression per asset and horizon.

The answer goes back from logarithms with exp(m + s^2 / 2) and is kept inside the range seen while fitting. A regression
that minimises QLIKE already gives the mean, and needs no such correction.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Mask, Matrix, Panel, Rows, future_variance
from quantlab.models.reference._by_asset import Numbers, align, load, lowest, said, store
from quantlab.models.reference._regression import Cube, least_qlike, least_squares, usable
from quantlab.rolling import trailing

RECENT = 5  # sessions in which a fall still counts


class Params(Strict):
    averages: tuple[int, ...] = (1, 5, 22)
    floor_quantile: float = 0.01  # of the positive variances of the window: a variance can be zero
    least_rows: int = 250
    loss: Literal["squares", "qlike"] = "squares"
    falls: bool = False  # one more input: what the last sessions with a loss have moved
    market: bool = False  # three more: the same averages, of the whole universe
    iterated: bool = False  # one regression for the next session, repeated, instead of one for each horizon


class LogHar:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.horizons = params, (1,)
        self.assets: tuple[str, ...] = ()
        self.beta: Numbers = np.empty(0)  # [N, H, K]; the last column is s^2 / 2
        self.floor: Numbers = np.empty(0)  # [N]
        self.bounds: Numbers = np.empty(0)  # [N, H, 2]

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons, self.assets = horizons, panel.assets
        rows = slice(window.first, window.last + 1)
        self.floor = lowest(panel.variance[rows], self.params.floor_quantile)
        inputs = np.swapaxes(self._inputs(panel, self.floor, window.first, window.last), 0, 1)
        fits = [
            self._regression(inputs, np.maximum(future_variance(panel, h).value[rows], self.floor * h).T)
            for h in ((1,) if self.params.iterated else horizons)
        ]
        self.beta = np.stack([beta for beta, _ in fits], 1)
        self.bounds = np.stack([bounds for _, bounds in fits], 1)
        return FitReport(parameters=int(np.isfinite(self.beta).sum()))

    def _regression(self, inputs: Cube, outcome: Matrix) -> tuple[Numbers, Numbers]:
        """[N, K + 1] with half of the residual variance last, and [N, 2] the range seen, in logarithms."""
        x, y, use = usable(inputs, np.log(outcome))
        beta = least_squares(x, y)
        spread = ((y - (x @ beta[..., None])[..., 0]) ** 2).sum(1) / np.maximum(use.sum(1), 1) / 2
        if self.params.loss == "qlike":
            beta[:, 0] += spread
            beta, spread = least_qlike(x, np.where(use, outcome, 0.0), use, beta), np.zeros_like(spread)
        bounds = [np.where(use, y, np.inf).min(1), np.where(use, y, -np.inf).max(1)]
        enough = (use.sum(1) >= self.params.least_rows)[:, None]
        return np.where(enough, np.c_[beta, spread], np.nan), np.where(enough, np.stack(bounds, 1), np.nan)

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        beta, floor, bounds = (align(values, self.assets, panel) for values in (self.beta, self.floor, self.bounds))
        if self.params.iterated:
            return said(origins, self.horizons, variance=self._path(panel, origins, beta, floor, bounds))
        first = int(origins[0])
        inputs = self._inputs(panel, floor, first, int(origins[-1]))[origins - first]
        log = np.einsum("onk,nhk->onh", inputs, beta[..., :-1]) + beta[..., -1]
        return said(origins, self.horizons, variance=np.exp(np.clip(log, bounds[..., 0], bounds[..., 1])))

    def _path(self, panel: Panel, origins: Rows, beta: Numbers, floor: Numbers, bounds: Numbers) -> Numbers:
        """[O, N, H]. What is expected of each session enters the averages that predict the one after it."""
        reach, ahead = max(*self.params.averages, RECENT), max(self.horizons)
        back = origins[:, None] + np.arange(1 - reach, 1 + ahead)
        there = ((back >= 0) & (back <= origins[:, None]))[..., None]
        moved = np.where(there, panel.variance[np.where(there[..., 0], back, 0)], np.nan)  # [O, reach + ahead, N]
        fallen = np.where(there, _falls(panel.returns)[np.where(there[..., 0], back, 0)], np.nan)
        for now in range(reach, reach + ahead):
            averages = [_mean(moved[:, now - k : now]) for k in self.params.averages]
            inputs = self._columns(averages, _mean(fallen[:, now - RECENT : now]), panel.members[origins], floor)
            log = np.einsum("onk,nk->on", inputs, beta[:, 0, :-1]) + beta[:, 0, -1]
            moved[:, now] = np.exp(np.clip(log, bounds[:, 0, 0], bounds[:, 0, 1]))
            fallen[:, now] = moved[:, now] / 2  # the next return falls as often as it rises
        total = moved[:, reach:].cumsum(1)
        return np.stack([total[:, h - 1] for h in self.horizons], -1)

    def _inputs(self, panel: Panel, floor: Numbers, first: int, last: int) -> Numbers:
        """[T, N, K] for the rows from `first` to `last`; NaN until there are enough sessions."""
        start = max(first - max(*self.params.averages, RECENT) + 1, 0)
        near = slice(start, last + 1)
        averages = [trailing(panel.variance[near], k) for k in self.params.averages]
        fall = trailing(_falls(panel.returns[near]), RECENT)
        return self._columns(averages, fall, panel.members[near], floor)[first - start :]

    def _columns(self, averages: Sequence[Matrix], fall: Matrix, members: Mask, floor: Numbers) -> Numbers:
        """[..., N, K]: a constant, the logarithm of each average and, if asked, recent falls and the whole market."""
        own = [np.log(np.maximum(average, floor)) for average in averages]
        columns = [np.ones_like(own[0]), *own]
        if self.params.falls:
            columns.append(np.log(np.maximum(fall, floor / 10)))
        if self.params.market:
            columns += [np.broadcast_to(_market(each, members), each.shape) for each in own]
        return np.stack(columns, -1)

    def save(self, folder: Path) -> None:
        document = {"params": self.params.model_dump(), "horizons": self.horizons, "assets": self.assets}
        store(folder, document, {"beta": self.beta, "floor": self.floor, "bounds": self.bounds})


def _falls(returns: Matrix) -> Matrix:
    return np.minimum(returns, 0) ** 2


def _mean(window: Numbers) -> Matrix:
    """[O, k, N] -> [O, N], with the same rule as `trailing`: NaN when fewer than four in five have a value."""
    seen = np.isfinite(window)
    enough = seen.sum(1) >= 0.8 * window.shape[1]
    return np.where(enough, np.where(seen, window, 0).sum(1) / np.maximum(seen.sum(1), 1), np.nan)


def _market(log: Matrix, members: Mask) -> Matrix:
    """[..., 1] average over whoever is in the universe that day."""
    use = members & np.isfinite(log)
    count = use.sum(-1, keepdims=True)
    return np.where(count > 0, np.where(use, log, 0).sum(-1, keepdims=True) / np.maximum(count, 1), np.nan)


def read(folder: Path, runtime: Runtime) -> LogHar:
    document, arrays = load(folder)
    model = LogHar(Params.model_validate(document["params"]), runtime)
    model.horizons, model.assets = tuple(document["horizons"]), tuple(document["assets"])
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
