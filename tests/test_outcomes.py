"""What forecasts are scored on, against the same sums done one by one."""

from dataclasses import replace

import numpy as np
import pytest

from quantlab.contracts.panel import HORIZONS, Panel, future_return, future_variance
from quantlab.workspace import Workspace


@pytest.mark.parametrize("horizon", HORIZONS)
def test_an_outcome_is_what_the_next_sessions_add_up_to(small_panel: Panel, horizon: int) -> None:
    rng = np.random.default_rng(horizon)
    gaps = rng.random(small_panel.variance.shape) < 0.3
    panel = replace(
        small_panel,
        variance=np.where(gaps, np.nan, small_panel.variance),
        returns=np.where(gaps, np.nan, small_panel.returns),
    )
    variance, moved = future_variance(panel, horizon), future_return(panel, horizon)
    rows = np.r_[rng.integers(0, len(panel.sessions), 150), np.arange(-horizon - 1, 0) + len(panel.sessions)]
    for t in rows.tolist():
        for n in range(len(panel.assets)):
            risk, gain = (daily[t + 1 : t + 1 + horizon, n] for daily in (panel.variance, panel.returns))
            known, seen = t + horizon < len(panel.sessions), int(np.isfinite(risk).sum())
            enough = seen > 0 if variance.truncated[t, n] else 2 * seen > horizon
            whole = np.nansum(risk) * horizon / max(seen, 1)
            assert variance.value[t, n] == pytest.approx(whole if known and enough else np.nan, nan_ok=True)
            assert moved.value[t, n] == pytest.approx(np.nansum(gain) if known and seen else np.nan, nan_ok=True)


def test_what_is_scored_is_the_top_of_the_universe_and_one_fund_of_each_index(space: Workspace) -> None:
    panel, window = space.panel("B"), space.protocol.scored["B"]
    scored = space.protocol.scored_rows(panel, "B")
    days = np.flatnonzero(scored.any(1))
    assert (panel.sessions[days[0]], panel.sessions[days[-1]]) == (window.first, window.last)
    companies = [n for n, name in enumerate(panel.assets) if name.startswith("S")]
    assert set(scored[days][:, companies].sum(1).tolist()) == {space.protocol.evaluated_rank}
    assert scored[days, panel.symbols.index("SPX")].all()
    assert not scored[:, panel.symbols.index("GLX")].any()
    fewer = space.protocol.scored_rows(panel, "B", places=2)
    assert set(fewer[days][:, companies].sum(1).tolist()) == {2}
