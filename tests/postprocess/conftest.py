"""A panel with the numbers that each test decides, and a forecast that is wrong in a known way."""

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from quantlab import sessions
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.panel import HORIZONS, AssetKind, Compact, Matrix, Panel, Rows

type MakePanel = Callable[..., Panel]
type MakeForecast = Callable[..., Forecast]


@pytest.fixture
def make_panel() -> MakePanel:
    def build(
        variance: Matrix,
        returns: Matrix | None = None,
        member: Matrix | None = None,
        kinds: Sequence[AssetKind] | None = None,
    ) -> Panel:
        length, width = variance.shape
        days, closes = sessions.between(sessions.FIRST, sessions.LAST)
        nothing = np.zeros(variance.shape)
        rank = np.ones(variance.shape) if member is None else member
        return Panel(
            sessions=days[:length],
            closes=closes[:length],
            assets=tuple(f"a{n}" for n in range(width)),
            symbols=tuple(f"A{n}" for n in range(width)),
            kinds=tuple(kinds or [AssetKind.STOCK] * width),
            market=0,
            rank=rank.astype(np.int16),
            variance=variance,
            returns=nothing if returns is None else returns,
            overnight=nothing,
            dollar_volume=nothing,
            quality=np.zeros(variance.shape, np.uint16),
            features={},
            documents={},
            version="by hand",
        )

    return build


@pytest.fixture
def make_forecast() -> MakeForecast:
    def build(origins: Rows, horizons: tuple[int, ...] = HORIZONS, **fields: Compact) -> Forecast:
        clean = np.full(len(origins), "A")
        given = {name: np.asarray(values, np.float32) for name, values in fields.items()}
        return Forecast(origins=origins, horizons=horizons, cleanliness=clean, **given)

    return build
