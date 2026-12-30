"""Two measures of how much two months look like the two years before. They explain an alarm and never give one."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import ks_2samp

from quantlab.contracts.panel import Panel
from quantlab.monitoring.drift import limit, psi, shifts
from quantlab.monitoring.rules import Drift

RULES = Drift(recent=60, before=500)


def test_the_line_depends_on_how_many_there_are() -> None:
    """The research wrote 0.316, 0.102 and 0.051 for 60, 250 and 1000 against 500, instead of the usual 0.2."""
    found = [limit(Drift(recent=recent, before=500)) for recent in (60, 250, 1000)]
    assert found == pytest.approx([0.316, 0.102, 0.051], abs=5e-4)


def test_two_samples_of_the_same_seldom_pass_the_line() -> None:
    """The mean of the index is not zero but (k - 1)(1/n + 1/m); the research counted 9 % beyond the line."""
    rng = np.random.default_rng(0)
    found = np.asarray([psi(rng.standard_normal(60), rng.standard_normal(500)) for _ in range(2000)])
    assert found.mean() == pytest.approx(0.19, abs=0.02)
    assert (found > limit(RULES)).mean() < 0.12
    assert (found > 0.2).mean() > 0.3  # the line of the manuals would shout in one out of three


def test_the_index_is_the_one_of_the_formula() -> None:
    before = np.arange(100.0)
    recent = np.r_[np.full(8, 5.0), np.full(2, 95.0)]  # 80 % in the first tenth, 20 % in the last one
    now, then = np.full(10, 1e-4), np.full(10, 0.1)
    now[0], now[-1] = 0.8, 0.2
    assert psi(recent, before) == pytest.approx(((now - then) * np.log(now / then)).sum())


def moved(panel: Panel, row: int) -> Panel:
    """The same prices, with the returns of the last sessions three times as large."""
    returns = panel.returns.copy()
    returns[row - 59 :] *= 3
    return replace(panel, returns=returns, features={"calm": np.ones_like(returns, np.float32)})


def test_it_says_which_variable_has_moved(small_panel: Panel) -> None:
    row = 600
    watched = small_panel.members
    before, after = (
        {shift.name: shift for shift in shifts(panel, watched, row, RULES)}
        for panel in (small_panel, moved(small_panel, row))
    )
    assert after["return"].psi > limit(RULES) > before["return"].psi
    assert after["return"].ks_p < 0.01 < before["return"].ks_p
    assert after["variance"] == before["variance"]
    assert (after["calm"].psi, after["calm"].ks_p) == (0, 1)
    distances = [shift.psi for shift in after.values()]
    assert distances == sorted(distances, reverse=True)  # what has moved most goes first


def test_one_number_per_session_and_nothing_later(small_panel: Panel) -> None:
    """The assets move together: taken one by one they would pass for hundreds of independent observations."""
    row, watched = 600, small_panel.members
    daily = np.nanmean(np.where(watched, small_panel.returns, np.nan)[row - 559 : row + 1], 1)
    recent, before = daily[-60:], daily[:500]
    (found,) = [shift for shift in shifts(small_panel, watched, row, RULES) if shift.name == "return"]
    assert (found.psi, found.ks_p) == pytest.approx((psi(recent, before), ks_2samp(recent, before).pvalue))
    assert shifts(small_panel.until(row), watched[: row + 1], row, RULES) == shifts(small_panel, watched, row, RULES)


def test_without_enough_sessions_it_says_nothing(small_panel: Panel) -> None:
    assert shifts(small_panel, small_panel.members, 500, RULES) == ()
