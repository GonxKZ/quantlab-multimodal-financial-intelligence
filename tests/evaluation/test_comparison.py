"""The test that decides, on series where the answer is known, and the ones published next to it."""

from collections.abc import Callable
from importlib import import_module
from typing import Any

import numpy as np
import pytest
from scipy import stats
from scipy.signal import lfilter

from quantlab.contracts.panel import Matrix
from quantlab.evaluation import comparison
from quantlab.evaluation.comparison import coroneo_iacone, diebold_mariano

corrections: Any = import_module("statsmodels.stats.multitest")  # neither has types
tests: Any = import_module("statsmodels.tsa.stattools")


@pytest.mark.parametrize(
    ("sessions", "many"), [(487, 4), (1519, 6), (1295, 5), (1296, 6), (256, 4), (255, 3), (757 + 1006, 6), (3, 1)]
)
def test_the_ordinates_grow_with_the_fourth_root(sessions: int, many: int) -> None:
    assert comparison.ordinates(sessions) == many


def test_the_noise_is_the_first_part_of_the_periodogram() -> None:
    """The formula of the article, term by term."""
    series = np.random.default_rng(0).normal(0.1, 1, 487)
    found, sessions, many = coroneo_iacone(series), 487, 4
    t = np.arange(1, sessions + 1)
    power = [
        abs(np.sum(series * np.exp(-1j * 2 * np.pi * j / sessions * t))) ** 2 / (2 * np.pi * sessions)
        for j in range(1, many + 1)
    ]
    assert found.noise == pytest.approx(np.sqrt(2 * np.pi * np.mean(power)), rel=1e-10)
    assert found.statistic == pytest.approx(np.sqrt(sessions) * series.mean() / found.noise, rel=1e-12)
    assert found.degrees == 8
    assert found.p == pytest.approx(2 * stats.t.sf(abs(found.statistic), 8), rel=1e-10)
    low, high = found.interval(0.9)
    assert (low, high) == pytest.approx(
        stats.t.interval(0.9, 8, loc=series.mean(), scale=found.noise / np.sqrt(sessions)), rel=1e-10
    )


def test_noise_is_rejected_one_time_in_twenty() -> None:
    """The same 4000 series as in the study that chose the test: 202 rejections, and 207 with Diebold-Mariano."""
    series = np.random.default_rng(0).standard_normal((4000, 500))
    assert np.mean([coroneo_iacone(d).p < 0.05 for d in series]) == pytest.approx(0.0505, abs=1e-9)
    assert np.mean([diebold_mariano(d, 1).p < 0.05 for d in series]) == pytest.approx(0.05175, abs=1e-9)


@pytest.mark.parametrize(("sessions", "often"), [(487, 0.10167), (1519, 0.05)])
def test_two_equal_models_with_a_bias_that_lasts_weeks_are_seldom_told_apart(
    equal_models: Callable[..., Matrix], sessions: int, often: float
) -> None:
    """What decides against Diebold-Mariano, which sees a winner in half of these."""
    series = equal_models(600, sessions, 0.98)
    rejected = np.mean([coroneo_iacone(d).p < 0.05 for d in series])
    assert rejected == pytest.approx(often, abs=1e-4)
    assert rejected < 0.15
    assert np.mean([diebold_mariano(d, 1).p < 0.05 for d in series]) > 0.4


@pytest.mark.parametrize("sessions", [487, 1519])
def test_a_planted_difference_is_found_as_often_as_calculated(sessions: int) -> None:
    """The long-run deviation of this noise is known: 1 / (1 - 0.5). The rest is a Student t that is not centred."""
    times, persistence = 3000, 0.5
    shocks = np.random.default_rng(3).standard_normal((times, sessions + 200))
    noise = np.asarray(lfilter([1.0], [1.0, -persistence], shocks, axis=1), np.float64)[:, 200:]
    deviation, many = 1 / (1 - persistence), comparison.ordinates(sessions)
    limit = stats.t.ppf(0.975, 2 * many)
    for shift in (limit, limit + stats.t.ppf(0.8, 2 * many)):
        planted = -shift * deviation / np.sqrt(sessions)
        found = np.mean([(c := coroneo_iacone(d + planted)).p < 0.05 and c.mean < 0 for d in noise])
        assert found == pytest.approx(stats.nct.sf(limit, 2 * many, shift), abs=0.03)


def test_the_interval_has_the_truth_inside_nine_times_in_ten() -> None:
    series = np.random.default_rng(4).normal(0.3, 1, (3000, 487))
    intervals = [coroneo_iacone(d).interval(0.9) for d in series]
    assert np.mean([low <= 0.3 <= high for low, high in intervals]) == pytest.approx(0.9, abs=0.02)


def test_diebold_mariano_is_the_one_of_statsmodels() -> None:
    """They weigh the lags in another way, so both agree where there is none, and its correction where there are."""
    d = np.random.default_rng(5).normal(0.05, 1, 300)
    nothing = np.zeros(300)

    def second(_: Matrix, loss: Matrix) -> Matrix:
        return loss

    def reference(horizon: int) -> tuple[float, float]:
        done = tests.diebold_mariano_test(
            nothing, d, nothing, lags=0, criterion=second, harvey_adj=True, horizon=horizon
        )
        return float(done.statistic), float(done.pvalue)

    ours = diebold_mariano(d, 1)
    assert (ours.statistic, ours.p) == pytest.approx(reference(1), rel=1e-9)
    centred = d - d.mean()
    lags = sum(centred[j:] @ centred[:-j] for j in range(1, 5))
    factor = np.sqrt((centred @ centred) / (centred @ centred + 2 * lags))
    assert diebold_mariano(d, 5).statistic == pytest.approx(reference(5)[0] * factor, rel=1e-9)


def test_diebold_mariano_may_have_no_answer() -> None:
    """Its variance can be negative when the errors of one day are undone by the next one."""
    d = 0.1 + np.tile([1.0, -1.0], 50)
    found = diebold_mariano(d, 2)
    assert np.isnan([found.statistic, found.p]).all()


PUBLISHED = np.asarray([4.66, 0.85, 2.71, 0.05, 3.00, 0.84, 0.0, 0.0, 0.60, 1.28]) / 100


def test_the_corrections_repeat_the_example_of_harvey_liu_and_zhu() -> None:
    """Ten factors and their p-values: Holm keeps four, and Benjamini, Hochberg and Yekutieli keep six."""
    assert (comparison.holm(PUBLISHED) < 0.05).sum() == 4
    assert (comparison.benjamini_yekutieli(PUBLISHED) < 0.05).sum() == 6


def test_the_corrections_are_the_ones_of_statsmodels() -> None:
    p = np.random.default_rng(6).uniform(size=25) ** 3
    by_holm, by_yekutieli = (corrections.multipletests(p, method=method)[1] for method in ("holm", "fdr_by"))
    np.testing.assert_allclose(comparison.holm(p), by_holm, rtol=1e-12)
    np.testing.assert_allclose(comparison.benjamini_yekutieli(p), by_yekutieli, rtol=1e-12)
    assert comparison.holm(np.empty(0)).size == comparison.benjamini_yekutieli(np.empty(0)).size == 0


def switching(times: int, sessions: int, rng: np.random.Generator) -> Matrix:
    """[times, sessions] a state that lasts fifty sessions on average, and is on one day in five."""
    state = np.zeros((times, sessions))
    now = rng.random(times) < 0.2
    for t in range(sessions):
        state[:, t] = now
        change = np.where(now, 1 / 50, 1 / 200)
        now = now ^ (rng.random(times) < change)
    return state


def test_the_coefficient_of_the_state_is_the_one_of_a_regression() -> None:
    rng = np.random.default_rng(7)
    state = switching(1, 800, rng)[0]
    d = -0.2 * state + rng.normal(size=800)
    found = comparison.on_state(d, state)
    slope = float(np.cov(state, d)[0, 1] / np.var(state, ddof=1))
    assert found.mean == pytest.approx(slope, rel=1e-10)
    # its error is the one of the mean of (state - mean) * residual, over the variance of the state
    centred = state - state.mean()
    residual = d - d.mean() - found.mean * centred
    by_hand = coroneo_iacone(centred * residual).noise / float(np.mean(centred**2))
    assert found.noise == pytest.approx(by_hand, rel=1e-10)
    assert found.degrees == 2 * comparison.ordinates(800)


def test_the_state_is_blamed_seldom_if_it_does_nothing_and_often_if_it_does() -> None:
    rng = np.random.default_rng(8)
    state, d = switching(1000, 1519, rng), rng.normal(size=(1000, 1519))
    mixed = [(s, x) for s, x in zip(state, d, strict=True) if 100 < s.sum() < 1419]
    assert len(mixed) > 800
    idle = np.mean([comparison.on_state(x, s).p < 0.05 for s, x in mixed])
    acts = np.mean([comparison.on_state(x - 0.6 * s, s).p < 0.05 for s, x in mixed])
    assert idle < 0.10
    assert acts > 0.9


def test_a_state_that_never_changes_explains_nothing() -> None:
    found = comparison.on_state(np.random.default_rng(9).normal(size=300), np.zeros(300))
    assert np.isnan([found.mean, found.noise, found.p]).all()


def test_the_dates_without_a_state_do_not_count() -> None:
    rng = np.random.default_rng(10)
    state, d = switching(1, 900, rng)[0], rng.normal(size=900)
    state[:100] = np.nan
    assert comparison.on_state(d, state) == comparison.on_state(d[100:], state[100:])


def test_the_fluctuation_is_the_local_mean_over_the_noise_of_all() -> None:
    d = np.random.default_rng(11).normal(size=400)
    path, limit = comparison.fluctuation(d, 0.3)
    window, noise = 120, coroneo_iacone(d).noise
    assert limit == 3.012
    assert len(path) == 400 - window + 1
    for start in (0, 57, 280):
        assert path[start] == pytest.approx(d[start : start + window].sum() / (noise * np.sqrt(window)), rel=1e-9)
    with pytest.raises(ValueError, match="share"):
        comparison.fluctuation(d, 0.25)


def test_an_advantage_of_a_few_months_is_seen_in_the_fluctuation() -> None:
    d = np.random.default_rng(12).normal(size=1519)
    d[600:760] -= 1.5
    path, limit = comparison.fluctuation(d, 0.1)
    assert path.min() < -limit
    assert 550 < path.argmin() < 650


def test_a_difference_that_is_always_zero_is_no_difference() -> None:
    found = coroneo_iacone(np.zeros(487))
    assert (found.mean, found.p, found.interval(0.9)) == (0, 1, (0, 0))


def test_too_few_dates_have_no_answer() -> None:
    found = coroneo_iacone(np.asarray([1.0, 2.0]))
    assert found.mean == 1.5
    assert np.isnan([found.noise, found.p]).all()
    assert np.isnan(coroneo_iacone(np.empty(0)).mean)
