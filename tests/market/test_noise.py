"""The noise keeps what the variables are and loses what they say."""

from dataclasses import replace

import numpy as np
import pytest

from quantlab import discovery
from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import Compact, Panel, future_variance
from quantlab.contracts.tables import MemoryTables
from quantlab.placebos.market import noise


@pytest.fixture(scope="module")
def panel(small_panel: Panel, market: MemoryTables) -> Panel:
    spec = discovery.load("quantlab.features", "market.volatility", FeatureSpec)
    places: Compact = np.indices(small_panel.rank.shape).astype(np.float32)
    where = {"row": places[0], "column": places[1]}
    return replace(small_panel, features={**spec.compute(small_panel, market), **where})


def test_the_donor_is_a_member_of_an_earlier_session(panel: Panel) -> None:
    """Two variables that say where they come from: they arrive together, and from the same donor."""
    broken = noise.apply(panel, 0).features
    first = int(panel.members.any(1).argmax())
    assert np.isnan(broken["row"][: first + 1]).all()
    row, column = (broken[name][first + 1 :].astype(np.int64) for name in ("row", "column"))
    today = np.arange(first + 1, len(panel.sessions))[:, None]
    assert (row < today).all()
    assert panel.members[row, column].all()
    assert len(np.unique(row[-1])) > 1
    assert not np.array_equal(broken["5"], noise.apply(panel, 1).features["5"], equal_nan=True)


def test_the_distribution_stays_and_the_relation_goes(panel: Panel) -> None:
    broken, target = noise.apply(panel, 0).features, future_variance(panel, 1).value
    late = panel.members.copy()
    late[:500] = False
    for name in ("1", "22", "falls_5", "long"):
        real, fake = panel.features[name][panel.members], broken[name][late]
        assert abs(np.isfinite(real).mean() - np.isfinite(fake).mean()) < 0.1
        levels = [0.1, 0.5, 0.9]
        distance = np.nanquantile(real, levels) - np.nanquantile(fake, levels)
        assert np.abs(distance).max() < 0.25 * np.nanstd(real)

    def relation(values: Compact) -> float:
        use = late & np.isfinite(values) & np.isfinite(target)
        return float(np.corrcoef(values[use], np.log(target[use]))[0, 1])

    assert relation(panel.features["22"]) > 0.15
    assert abs(relation(broken["22"])) < 0.05
