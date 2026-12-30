"""Weights that follow a forecast, and the two portfolios that follow none. All of them decide at the same closes."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.panel import Compact, Mask, Matrix, Rows
from quantlab.errors import UserError
from quantlab.portfolio.costs import Rules

YEAR: Final = 252  # sessions


@dataclass(frozen=True, slots=True)
class Outlook:
    """What a method said at each decision about a session inside the horizon. NaN where it said nothing."""

    variance: Matrix | None  # [D, N]
    mean: Matrix | None  # [D, N]

    @property
    def known(self) -> Mask:
        """[D, N] of which assets it says all that it says of any."""
        given = [np.isfinite(values) for values in (self.variance, self.mean) if values is not None]
        return np.logical_and.reduce(given)


def calendar(first: int, last: int, every: int) -> Rows:
    """Rows of the closes that decide. The last session is not one of them: its orders would have no open."""
    return np.arange(first, last, every, dtype=np.int64)


def outlook(said: Forecast, dates: Rows, horizon: int) -> Outlook:
    if horizon not in said.horizons:
        raise UserError(f"nothing is said {horizon} sessions ahead, only {', '.join(map(str, said.horizons))}")
    if dates[0] < said.origins[0]:
        raise UserError("it has not said anything yet at the first decision")
    if dates[-1] > said.origins[-1]:
        raise UserError("it does not say anything any more at the last decision")
    rows, h = np.searchsorted(said.origins, dates), said.horizons.index(horizon)

    def daily(values: Compact | None) -> Matrix | None:
        return None if values is None else values[rows, :, h].astype(np.float64) / horizon

    return Outlook(variance=daily(said.variance), mean=daily(said.mean))


def volatility_target(seen: Outlook, assets: Mask, market: int, rules: Rules) -> Matrix | None:
    """All in the fund of the market when it is calm, and less the more volatility is expected."""
    if seen.variance is None:
        return None
    expected = np.sqrt(YEAR * seen.variance[:, market])
    with np.errstate(divide="ignore"):
        exposure = np.minimum(rules.volatility / expected, rules.most)
    weights = np.zeros(assets.shape)
    weights[:, market] = exposure
    return np.where(np.isfinite(exposure)[:, None], weights, np.nan)


def inverse_variance(seen: Outlook, assets: Mask, market: int, rules: Rules) -> Matrix | None:
    """Something of every asset, half as much of the one with twice the variance."""
    if seen.variance is None:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.where(assets & (seen.variance > 0), 1 / seen.variance, 0)
    return _shares(np.where(np.isfinite(inverse), inverse, 0))


def return_sign(seen: Outlook, assets: Mask, market: int, rules: Rules) -> Matrix | None:
    """The same money in every asset: bought where a gain is expected, sold short where a loss is."""
    if seen.mean is None:
        return None
    there = assets & np.isfinite(seen.mean)
    return _shares(there.astype(np.float64)) * np.where(there, np.sign(seen.mean), 0)


type Rule = Callable[[Outlook, Mask, int, Rules], Matrix | None]
FOLLOWERS: Final[Mapping[str, Rule]] = {
    "volatility_target": volatility_target,
    "inverse_variance": inverse_variance,
    "return_sign": return_sign,
}


def equal_weights(assets: Mask) -> Matrix:
    return _shares(assets.astype(np.float64))


def buy_and_hold(assets: Mask, market: int) -> Matrix:
    """All in the fund of the market. Deciding the same every time only completes an order that did not fit."""
    weights = np.zeros(assets.shape)
    weights[:, market] = 1
    return weights


def _shares(amounts: Matrix) -> Matrix:
    """Each row adds up to one. A row without anything decides nothing, and it is all NaN."""
    total = amounts.sum(1, keepdims=True)
    return np.divide(amounts, total, out=np.full(amounts.shape, np.nan), where=total > 0)
