"""The invented market with every variable that comes from prices, and models that take a second to fit."""

from collections.abc import Callable
from dataclasses import replace
from datetime import date

import pytest

from quantlab import discovery
from quantlab.assemble import assemble
from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel
from quantlab.contracts.tables import MemoryTables

VARIABLES = tuple(name for name in discovery.names("quantlab.features") if name.startswith("market."))


@pytest.fixture(scope="session")
def build(market: MemoryTables) -> Callable[[date], Panel]:
    """The panel that somebody would have built at the close of a day."""
    return lambda last: assemble(market, date(2014, 1, 2), last, "SPX", VARIABLES)


@pytest.fixture(scope="session")
def panel(build: Callable[[date], Panel]) -> Panel:
    return build(date(2016, 12, 30))


@pytest.fixture(scope="session")
def describe() -> Callable[[Panel], Panel]:
    """Put its variables in a panel that did not come from tables."""

    def described(panel: Panel) -> Panel:
        features: dict[str, Compact] = {}
        for name in VARIABLES:
            given = discovery.load("quantlab.features", name, FeatureSpec).compute(panel, MemoryTables({}, "none"))
            features |= {f"{name}.{label}": values for label, values in given.items()}
        return replace(panel, features=features)

    return described
