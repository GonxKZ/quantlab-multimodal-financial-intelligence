"""Every loss against another implementation, or against the exact numbers of a distribution that is known.

The exact numbers come from the study that chose these formulas: returns with a Student t of five degrees and variance
one, and expectations that add over its quantiles instead of simulating.
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy import stats

from quantlab.contracts.forecasts import DECILES, LEVELS
from quantlab.contracts.panel import Matrix
from quantlab.evaluation import losses

sr: Any = import_module("scoringrules")  # it has no types

DEGREES = 5.0
UNIT = np.sqrt((DEGREES - 2) / DEGREES)  # scale of a t with five degrees and variance one
POINTS = 200_000


@pytest.fixture(scope="module")
def outcomes() -> Matrix:
    """The whole distribution of the returns, by its quantiles."""
    return UNIT * stats.t.ppf((np.arange(POINTS) + 0.5) / POINTS, DEGREES)


def tail(alpha: float, scale: float = UNIT) -> tuple[float, float]:
    """Quantile and mean of what is below it."""
    q = float(stats.t.ppf(alpha, DEGREES))
    mean = -float(stats.t.pdf(q, DEGREES)) / alpha * (DEGREES + q * q) / (DEGREES - 1)
    return scale * q, scale * mean


def test_the_quantile_loss_is_the_one_of_scoringrules() -> None:
    rng = np.random.default_rng(0)
    outcome = rng.standard_t(5, 50)
    for levels in (DECILES, LEVELS):
        said = np.sort(rng.normal(size=(50, len(levels))), -1)
        expected = sr.crps_quantile(outcome, said, np.asarray(levels))
        np.testing.assert_allclose(losses.quantile_loss(outcome, said, levels), expected, rtol=1e-12)


def test_the_grid_moves_the_crps_and_the_trapezoids_correct_most_of_it(outcomes: Matrix) -> None:
    exact = float(np.mean(sr.crps_t(outcomes, DEGREES, 0.0, UNIT)))
    deciles = np.tile(UNIT * stats.t.ppf(DECILES, DEGREES), (POINTS, 1))
    fifteen = np.tile(UNIT * stats.t.ppf(LEVELS, DEGREES), (POINTS, 1))
    assert losses.quantile_loss(outcomes, deciles, DECILES).mean() / exact == pytest.approx(1.08937, abs=2e-5)
    assert losses.crps(outcomes, deciles, DECILES).mean() / exact == pytest.approx(0.98044, abs=2e-5)
    assert losses.crps(outcomes, fifteen, LEVELS).mean() / exact == pytest.approx(1, abs=0.01)


@pytest.mark.parametrize(
    ("scale", "more"),
    [(0.7, 0.28472), (0.8, 0.09938), (0.9, 0.01997), (1.1, 0.01368), (1.2, 0.04632), (1.3, 0.08940)],
)
def test_a_wrong_volatility_costs_what_was_calculated(outcomes: Matrix, scale: float, more: float) -> None:
    quantile, shortfall = tail(0.025)
    truth = losses.fz0(outcomes, np.full(POINTS, quantile), np.full(POINTS, shortfall), 0.025).mean()
    wrong = losses.fz0(outcomes, np.full(POINTS, scale * quantile), np.full(POINTS, scale * shortfall), 0.025).mean()
    assert wrong - truth == pytest.approx(more, abs=1e-4)


def test_a_normal_tail_costs_more_than_a_tenth_of_volatility(outcomes: Matrix) -> None:
    quantile, shortfall = tail(0.025)
    thin = float(stats.norm.ppf(0.025))
    truth = losses.fz0(outcomes, np.full(POINTS, quantile), np.full(POINTS, shortfall), 0.025).mean()
    normal = -float(stats.norm.pdf(thin)) / 0.025
    said = losses.fz0(outcomes, np.full(POINTS, thin), np.full(POINTS, normal), 0.025).mean()
    assert said - truth == pytest.approx(0.01286, abs=1e-4)


@pytest.mark.parametrize(("quantile", "shortfall"), [(0.01, -0.02), (-0.01, 0.0), (0.0, 0.0), (np.nan, -1.0)])
def test_a_tail_that_is_not_a_loss_has_no_score(quantile: float, shortfall: float) -> None:
    said = losses.fz0(np.zeros(1), np.asarray([quantile]), np.asarray([shortfall]), 0.025)
    assert np.isnan(said).all()


def test_the_likelihood_is_the_one_of_a_t_with_that_variance() -> None:
    rng = np.random.default_rng(1)
    outcome, mean, variance = rng.normal(size=40), rng.normal(size=40), rng.lognormal(size=40)
    degrees = rng.uniform(2.5, 30, 40)
    scale = np.sqrt(variance * (degrees - 2) / degrees)
    expected = sr.logs_t(outcome, degrees, mean, scale)
    np.testing.assert_allclose(losses.likelihood(outcome, mean, variance, degrees), expected, rtol=1e-10)
    normal = sr.logs_normal(outcome, mean, np.sqrt(variance))
    np.testing.assert_allclose(losses.likelihood(outcome, mean, variance, np.full(40, np.inf)), normal, rtol=1e-10)
    np.testing.assert_allclose(losses.likelihood(outcome, mean, variance, np.full(40, 1e7)), normal, rtol=1e-5)


@given(st.floats(-0.3, 0.3), st.floats(1e-8, 1e-1))
def test_a_normal_likelihood_without_mean_is_half_of_qlike(outcome: float, variance: float) -> None:
    """So the two are one experiment, with the squared return as the truth."""
    said = losses.likelihood(np.asarray([outcome]), np.zeros(1), np.asarray([variance]), np.asarray([np.inf]))
    half = losses.qlike(np.asarray([outcome**2]), np.asarray([variance])) / 2
    np.testing.assert_allclose(said, half + np.log(2 * np.pi) / 2, rtol=1e-9, atol=1e-9)


def test_the_brier_score_is_the_one_of_scoringrules() -> None:
    rng = np.random.default_rng(2)
    probability, happened = rng.uniform(size=30), rng.random(30) < 0.3
    expected = sr.brier_score(happened.astype(np.float64), probability)
    np.testing.assert_allclose(losses.brier(happened, probability), expected, rtol=1e-12)


def test_a_volatility_is_told_in_percent_a_year() -> None:
    """One per cent a day is sqrt(252) per cent a year, whatever the horizon."""
    variance = np.asarray([1, 5, 21]) * 1e-4
    np.testing.assert_allclose(losses.annual_volatility(variance, np.asarray([1, 5, 21], np.int64)), np.sqrt(252), rtol=1e-12)
