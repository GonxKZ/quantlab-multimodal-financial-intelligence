"""What counts as an extreme move is fixed with what was known at the origin."""

import numpy as np
import pytest

from quantlab.contracts.panel import Panel, future_return
from quantlab.evaluation import events


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_the_limits_come_from_the_last_thousand_returns_already_resolved(small_panel: Panel, horizon: int) -> None:
    low, high = events.limits(small_panel, horizon)
    for now in (300, 754):
        ended = future_return(small_panel.until(now), horizon).value[: now - horizon + 1][-events.LAST :]
        for column in range(len(small_panel.assets)):
            mine = ended[np.isfinite(ended[:, column]), column]
            if len(mine) < events.LEAST:
                assert np.isnan([low[now, column], high[now, column]]).all()
            else:
                expected = np.quantile(mine, [events.TAIL, 1 - events.TAIL])
                np.testing.assert_allclose([low[now, column], high[now, column]], expected, rtol=1e-9)


def test_the_limits_do_not_know_the_future(small_panel: Panel) -> None:
    whole, cut = events.limits(small_panel, 5), events.limits(small_panel.until(500), 5)
    for one, other in zip(whole, cut, strict=True):
        np.testing.assert_allclose(one[:501], other, rtol=1e-12)
