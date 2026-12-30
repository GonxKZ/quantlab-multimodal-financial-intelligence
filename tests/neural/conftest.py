"""Two markets with a known answer: one hides a signal that is easy to see, and the other has nothing to learn."""

from dataclasses import replace

import numpy as np
import pytest

from quantlab.assemble import with_forecast
from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.panel import HORIZONS, Panel


@pytest.fixture(scope="session")
def planted(small_panel: Panel) -> Panel:
    """The invented market where each session with four times the usual variance is followed by one with a quarter."""
    turns = np.where(np.arange(len(small_panel.sessions)) % 2, 4.0, 0.25)[:, None]
    return replace(small_panel, variance=small_panel.variance * turns, returns=small_panel.returns * np.sqrt(turns))


@pytest.fixture(scope="session")
def noise(small_panel: Panel) -> Panel:
    """What the network corrects, `base`, is already the true variance. What happens is that times pure chance."""
    rng, shape = np.random.default_rng(0), small_panel.variance.shape
    missing = np.isnan(small_panel.variance)
    chance = np.where(missing, np.nan, 1e-4 * rng.chisquare(5, shape) / 5)
    moves = np.where(missing, np.nan, 1e-2 * rng.standard_normal(shape))
    truth = np.broadcast_to(1e-4 * np.asarray(HORIZONS), (*shape, len(HORIZONS))).astype(np.float32)
    said = Forecast(
        origins=np.arange(len(small_panel.sessions)),
        horizons=HORIZONS,
        cleanliness=np.full(len(small_panel.sessions), Cleanliness.BUILT.value),
        variance=truth,
    )
    return with_forecast(replace(small_panel, variance=chance, returns=moves), "base", said)
