"""The invented market with every variable that comes from prices, and models that take a second to fit."""

from collections.abc import Callable
from datetime import date

import pytest

from quantlab import discovery
from quantlab.assemble import assemble
from quantlab.contracts.panel import Panel
from quantlab.contracts.tables import MemoryTables

VARIABLES = tuple(name for name in discovery.names("quantlab.features") if name.startswith("market."))
type Build = Callable[[date], Panel]


@pytest.fixture(scope="session")
def build(market: MemoryTables) -> Build:
    """The panel that somebody would have built at the close of a day."""
    return lambda last: assemble(market, date(2014, 1, 2), last, "SPX", VARIABLES)


@pytest.fixture(scope="session")
def panel(build: Build) -> Panel:
    return build(date(2016, 12, 30))
