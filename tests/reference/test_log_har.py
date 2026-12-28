"""The regression of every asset at once is the same as one by one, and an asset that never moves breaks nobody."""

import numpy as np

from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, AssetKind, Matrix, Panel
from quantlab.models.reference.log_har import LogHar, Params


def _panel(variance: Matrix) -> Panel:
    rows, columns = variance.shape
    days = np.arange(rows, dtype=np.int64).astype("datetime64[D]")
    names = tuple(f"A{i}" for i in range(columns))
    return Panel(
        sessions=days,
        closes=days.astype("datetime64[us]"),
        assets=names,
        symbols=names,
        kinds=(AssetKind.STOCK,) * columns,
        market=0,
        rank=np.ones((rows, columns), np.int16),
        variance=variance,
        returns=np.zeros_like(variance),
        overnight=np.zeros_like(variance),
        dollar_volume=np.ones_like(variance),
        quality=np.zeros((rows, columns), np.uint16),
        features={},
        documents={},
        version="test",
    )


def _coefficients(variance: Matrix) -> Matrix:
    model = LogHar(Params(), Runtime())
    model.fit(_panel(variance), FitWindow(0, len(variance) - 1), HORIZONS, 0)
    return model.beta.reshape(variance.shape[1], -1)


def test_each_asset_gets_the_same_regression_alone_or_in_company() -> None:
    rng = np.random.default_rng(0)
    variance = np.exp(rng.normal(-9, 1, (700, 4)))
    variance[:, 1] = 1e-4  # never moves: its averages are the same number
    variance[:500, 2] = np.nan  # too short: 200 sessions
    together = _coefficients(variance)
    for column in range(4):
        np.testing.assert_allclose(together[column], _coefficients(variance[:, [column]])[0], rtol=1e-6)
    assert np.isfinite(together[[0, 1, 3]]).all()
    assert np.isnan(together[2]).all()

    model = LogHar(Params(), Runtime())
    panel = _panel(variance)
    model.fit(panel, FitWindow(0, 699), HORIZONS, 0)
    said = model.predict(panel, np.array([699])).variance
    assert said is not None
    np.testing.assert_allclose(said[0, 1], 1e-4 * np.array(HORIZONS), rtol=1e-3)
