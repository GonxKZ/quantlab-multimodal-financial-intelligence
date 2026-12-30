"""GARCH(1,1) and GJR(1,1) with Student-t errors on the daily returns, one per asset. The fit is in `native/`.

Every fit starts from scratch: from the last solution, a window in twelve ended 75 % away from the right variance.
Between two fits the coefficients stay and the variance moves with each session.
"""

from pathlib import Path

import numpy as np

from quantlab import _native
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import Panel, Rows
from quantlab.models.reference._by_asset import Numbers, align, load, said, since, store

QUIET = 5  # sessions without a price after which nobody expects another one


class Params(Strict):
    tilted: bool = False  # GJR: a fall moves the variance more than a rise of the same size
    sessions: int = 1000  # last ones of the fit window that it learns from
    least_rows: int = 500
    starts: int = 2  # searches of each fit


class Garch:
    def __init__(self, params: Params, runtime: Runtime) -> None:
        self.params, self.threads, self.horizons = params, runtime.threads, (1,)
        self.assets: tuple[str, ...] = ()
        self.last = np.datetime64("NaT", "D")  # session that `state` already knows
        self.coefficients: Numbers = np.empty(0)  # [N, 5] omega, gain, loss, beta and nu
        self.state: Numbers = np.empty(0)  # [N] variance of the session after `last`

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        self.horizons, self.assets, self.last = horizons, panel.assets, panel.sessions[window.last]
        first = max(window.first, window.last - self.params.sessions + 1)
        returns = panel.returns[first : window.last + 1]
        seen, moved = np.isfinite(returns), np.isfinite(returns) & (returns != 0)
        # where most sessions end at the last price, the likelihood grows without limit as the variance shrinks
        clear = (seen.sum(0) >= self.params.least_rows) & (2 * moved.sum(0) > seen.sum(0))
        fitted = np.flatnonzero(clear & seen[-QUIET:].any(0))
        found = _native.fit_windows(returns[:, fitted].T, self.params.tilted, self.params.starts, self.threads)
        self.coefficients = np.full((len(panel.assets), 5), np.nan)
        self.state = np.full(len(panel.assets), np.nan)
        self.coefficients[fitted], self.state[fitted] = found[:, :5], found[:, 6]
        return FitReport(
            parameters=len(fitted) * (5 if self.params.tilted else 4),
            details={"assets": len(fitted), "evaluations": int(found[:, 7].sum())},
        )

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        last = since(panel, self.last, origins)
        omega, gain, loss, beta, nu = align(self.coefficients, self.assets, panel).T
        persistence = (gain + loss) / 2 + beta
        path = [align(self.state, self.assets, panel)]
        today: Numbers
        for today in panel.returns[last + 1 : origins[-1] + 1]:
            moved = np.where(today < 0, loss, gain) * today**2 + beta * path[-1]
            path.append(omega + np.where(np.isfinite(today), moved, persistence * path[-1]))
        following, total = np.stack(path)[origins - last], np.zeros((len(origins), len(panel.assets)))
        sums: dict[int, Numbers] = {}
        for ahead in range(1, max(self.horizons) + 1):
            sums[ahead] = total = total + following
            following = omega + persistence * following
        variance = np.stack([sums[h] for h in self.horizons], -1)
        heavy = np.where(np.isfinite(variance), nu[:, None], np.nan)
        return said(origins, self.horizons, variance, np.where(np.isfinite(variance), 0.0, np.nan), heavy)

    def save(self, folder: Path) -> None:
        document = {
            "params": self.params.model_dump(),
            "horizons": self.horizons,
            "assets": self.assets,
            "last": str(self.last),
        }
        store(folder, document, {"coefficients": self.coefficients, "state": self.state})


def read(folder: Path, runtime: Runtime) -> Garch:
    document, arrays = load(folder)
    model = Garch(Params.model_validate(document["params"]), runtime)
    model.horizons, model.assets = tuple(document["horizons"]), tuple(document["assets"])
    model.last = np.datetime64(document["last"], "D")
    model.coefficients, model.state = arrays["coefficients"], arrays["state"]
    return model


SPEC = ModelSpec(
    card=ModelCard(
        name="garch",
        family="reference",
        summary="GARCH(1,1) or GJR(1,1) with Student-t errors on the daily returns, one per asset",
        sources=("https://doi.org/10.1016/0304-4076(86)90063-1", "https://doi.org/10.1111/j.1540-6261.1993.tb05128.x"),
    ),
    params=Params,
    create=Garch,
    read=read,
    smoke=Params(least_rows=60, starts=1),
)
