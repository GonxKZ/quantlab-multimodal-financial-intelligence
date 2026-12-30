"""Panels made by hand, for the models that learn something about each asset."""

from collections.abc import Callable

import numpy as np
import pytest

from quantlab.contracts.panel import AssetKind, Matrix, Panel

type Build = Callable[..., Panel]


@pytest.fixture(scope="session")
def panel_of() -> Build:
    """A panel of members with these daily variances, and with these returns if the test cares about them."""

    def build(variance: Matrix, returns: Matrix | None = None) -> Panel:
        rows, columns = variance.shape
        days = np.arange(rows, dtype=np.int64).astype("datetime64[D]")
        names = tuple(f"A{i}" for i in range(columns))
        there = np.isfinite(variance)
        return Panel(
            sessions=days,
            closes=days.astype("datetime64[us]"),
            assets=names,
            symbols=names,
            kinds=(AssetKind.STOCK,) * columns,
            market=0,
            rank=np.where(there, np.arange(1, columns + 1), 0).astype(np.int16),
            variance=variance,
            returns=np.where(there, 0.0, np.nan) if returns is None else returns,
            overnight=np.where(there, 0.0, np.nan),
            dollar_volume=np.where(there, 1.0, np.nan),
            quality=np.zeros((rows, columns), np.uint16),
            features={},
            documents={},
            version="test",
        )

    return build


@pytest.fixture(scope="session")
def prices(panel_of: Build) -> Panel:
    """Six assets whose volatility comes and goes: 1100 sessions of daily variances and returns that agree."""
    rng = np.random.default_rng(0)
    level = np.empty((1100, 6))
    now = np.zeros(6)
    for t in range(len(level)):
        now = 0.97 * now + 0.2 * rng.standard_normal(6)
        level[t] = now
    true = np.exp(level - 9)
    returns = np.sqrt(true) * rng.standard_t(6, true.shape) * np.sqrt(4 / 6)
    return panel_of(true * np.exp(rng.normal(-0.125, 0.5, true.shape)), returns)
