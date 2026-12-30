"""A model finds what is there to be found, and only that.

The market of the other tests does not serve here: its assets share a GARCH process, which these models learn better
than one regression for each asset. In this one Log-HAR is the truth, so nobody can improve it unless something else is
planted.
"""

from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from quantlab import models, sessions
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import AssetKind, Matrix, Panel, future_variance
from quantlab.evaluation.losses import qlike
from quantlab.placebos.market import noise

LENGTH, ASSETS, LAST = 1700, 16, 1199
SETTINGS: dict[str, dict[str, Any]] = {
    "random_forest": {"trees": 40},
    "quantile_forest": {"trees": 40},
    "xgboost": {"trees": 100, "leaves": 8},
    "lightgbm": {"trees": 100, "leaves": 8},
    "catboost": {"trees": 100, "depth": 3},
}


def invented(signal: float, seed: int = 0) -> Panel:
    """The logarithm of the variance follows its averages of a day, a week and a month.

    After a fall of the fund it is `signal` larger than after a rise. Log-HAR does not know the sign of a return.
    """
    rng = np.random.default_rng(seed)
    days, closes = (moments[:LENGTH] for moments in sessions.between(date(2008, 1, 2), date(2014, 12, 31)))
    shape = (LENGTH, ASSETS)
    shocks = rng.standard_normal(shape)
    shocks[:, 1:] = 0.6 * shocks[:, :1] + 0.8 * shocks[:, 1:]
    variance, returns = np.exp(rng.normal(-9, 0.5, shape)), np.zeros(shape)
    for t in range(22, LENGTH):
        past = [np.log(variance[t - length : t].mean(0)) for length in (1, 5, 22)]
        surprise = rng.normal(0, 0.5, ASSETS) + signal * ((returns[t - 1, 0] < 0) - 0.5)
        variance[t] = np.exp(-0.9 + 0.3 * past[0] + 0.35 * past[1] + 0.25 * past[2] + surprise)
        returns[t] = np.sqrt(variance[t]) * shocks[t]
    names = tuple(f"S{column:02d}" for column in range(ASSETS))
    return Panel(
        sessions=days,
        closes=closes,
        assets=names,
        symbols=names,
        kinds=(AssetKind.ETF, *[AssetKind.STOCK] * (ASSETS - 1)),
        market=0,
        rank=np.broadcast_to(np.arange(ASSETS, dtype=np.int16), shape),
        variance=variance,
        returns=returns,
        overnight=returns / 2,
        dollar_volume=np.exp(rng.normal(16, 0.3, shape)),
        quality=np.zeros(shape, np.uint16),
        features={},
        documents={},
        version="invented",
    )


def losses(panel: Panel, name: str, settings: dict[str, Any]) -> Matrix:
    model = models.get(name).build(settings, Runtime())
    model.fit(panel.until(LAST), FitWindow(252, LAST), (1,), 0)
    origins = np.arange(LAST + 1, LENGTH - 1)
    said = model.predict(panel, origins).variance
    assert said is not None
    return qlike(future_variance(panel, 1).value[origins], said[..., 0])[panel.members[origins]].reshape(
        len(origins), -1
    )


def judged(difference: NDArray[np.float64]) -> tuple[float, float]:
    """t of a mean that changes slowly, and what it takes to be sure at 1 %: the same one as in the study."""
    length = len(difference)
    waves = int(length ** (1 / 4))
    spectrum = np.abs(np.fft.rfft(difference - difference.mean())[1 : waves + 1]) ** 2 / (2 * np.pi * length)
    t = np.sqrt(length) * difference.mean() / np.sqrt(2 * np.pi * spectrum.mean())
    return float(t), float(stats.t(2 * waves).ppf(0.01))


@pytest.fixture(scope="module", params=["signal", "nothing", "noise"])
def case(request: pytest.FixtureRequest, describe: Callable[[Panel], Panel]) -> tuple[str, Panel, Matrix]:
    panel = describe(invented(signal=0 if request.param == "nothing" else 1))
    if request.param == "noise":  # the signal is there, but not in what the model reads
        panel = noise.apply(panel, 0)
    return request.param, panel, losses(panel, "reference.log_har", {})


@pytest.mark.parametrize("name", SETTINGS)
def test_a_planted_signal_is_found_and_nothing_else(case: tuple[str, Panel, Matrix], name: str) -> None:
    kind, panel, reference = case
    difference = (losses(panel, f"trees.{name}", {"horizons": [1], **SETTINGS[name]}) - reference).mean(1)
    t, sure = judged(difference)
    if kind == "signal":
        assert t < sure
        assert difference.mean() < -0.03
    else:
        assert t > sure
