"""The Sharpe ratio, its interval, and what several attempts do to it. The numbers of the papers are the reference."""

from itertools import combinations
from math import sqrt

import numpy as np
import pytest

from quantlab.contracts.panel import Matrix
from quantlab.portfolio.statistics import Shape, chance, luck, overfitting, shape

FOUND = 2.5 / sqrt(250)  # the example of Bailey and López de Prado (2014), page 9: 2.5 per year in 1250 sessions


def test_the_luck_of_a_hundred_attempts_is_the_one_of_the_paper() -> None:
    assert luck(sqrt(0.5 / 250), 100) == pytest.approx(0.1132, abs=5e-5)


@pytest.mark.parametrize(
    ("tried", "skewness", "kurtosis", "expected"),
    [(100, -3, 10, 0.9004), (46, -3, 10, 0.9505), (88, 0, 3, 0.9505)],
)
def test_the_deflated_ratio_is_the_one_of_the_paper(
    tried: int, skewness: float, kurtosis: float, expected: float
) -> None:
    found = Shape(sharpe=FOUND, skewness=skewness, kurtosis=kurtosis, sessions=1250)
    assert chance(found, luck(sqrt(0.5 / 250), tried)) == pytest.approx(expected, abs=5e-5)


def test_one_attempt_has_no_luck() -> None:
    assert luck(0.1, 1) == 0
    assert luck(0.1, 2) > 0
    assert luck(0, 100) == 0


def test_the_best_of_many_attempts_without_value_is_about_what_luck_says() -> None:
    drawn = np.random.default_rng(0).normal(0, 0.05, (20_000, 50))
    assert luck(0.05, 50) == pytest.approx(drawn.max(1).mean(), rel=0.02)


def test_the_shape_of_a_series() -> None:
    excess = np.random.default_rng(1).standard_t(8, 400) * 0.01 + 0.001
    found = shape(excess)
    assert found is not None
    centred = (excess - excess.mean()) / excess.std()
    assert found.sharpe == pytest.approx(excess.mean() / excess.std())
    assert found.skewness == pytest.approx((centred**3).mean())
    assert found.kurtosis == pytest.approx((centred**4).mean())
    assert found.sessions == 400


@pytest.mark.parametrize("excess", [np.zeros(50), np.full(50, 0.01), np.array([0.01]), np.empty(0)])
def test_a_portfolio_that_never_moves_has_no_ratio(excess: Matrix) -> None:
    assert shape(excess) is None


def test_the_interval_holds_the_true_ratio_about_as_often_as_it_says() -> None:
    """Of returns with heavy tails that lean to the losses, which is what a portfolio has."""
    rng = np.random.default_rng(2)
    draws = -rng.gamma(4, 0.005, (4000, 500)) + 0.0212
    true = (0.0212 - 0.02) / 0.01
    inside = 0
    for excess in draws:
        found = shape(excess)
        assert found is not None
        low, high = found.interval()
        inside += low < true < high
    assert inside / len(draws) == pytest.approx(0.95, abs=0.012)


def by_hand(excess: Matrix, blocks: int) -> float:
    """The procedure of Bailey, Borwein, López de Prado and Zhu, one combination after another."""
    size = len(excess) // blocks
    pieces = [excess[len(excess) - blocks * size :][k * size : (k + 1) * size] for k in range(blocks)]
    below: list[bool] = []
    for chosen in combinations(range(blocks), blocks // 2):
        inside = np.concatenate([pieces[k] for k in chosen])
        outside = np.concatenate([pieces[k] for k in range(blocks) if k not in chosen])
        best = int(np.argmax(inside.mean(0) / inside.std(0)))
        ratios = outside.mean(0) / outside.std(0)
        rank = 1 + sum(ratio < ratios[best] for ratio in ratios)
        below.append(bool(rank / (len(ratios) + 1) <= 0.5))
    return float(np.mean(below))


@pytest.mark.parametrize(("seed", "tried", "blocks"), [(0, 3, 4), (1, 8, 6), (2, 5, 8), (3, 12, 8)])
def test_the_odds_of_a_bad_choice_are_the_ones_counted_one_by_one(seed: int, tried: int, blocks: int) -> None:
    excess = np.random.default_rng(seed).normal(0.0002, 0.01, (blocks * 11 + 3, tried))
    assert overfitting(excess, blocks) == pytest.approx(by_hand(excess, blocks))


def test_choosing_among_equals_is_a_coin_and_choosing_the_good_one_is_not() -> None:
    rng = np.random.default_rng(4)
    noise = [overfitting(rng.normal(0, 0.01, (800, 20))) for _ in range(40)]
    assert None not in noise
    assert np.mean([odds for odds in noise if odds is not None]) == pytest.approx(0.5, abs=0.1)
    one_is_good = rng.normal(0, 0.01, (800, 20))
    one_is_good[:, 7] += 0.004
    assert overfitting(one_is_good) == pytest.approx(0, abs=0.01)


def test_there_is_nothing_to_choose_with_one_portfolio_or_with_few_sessions() -> None:
    assert overfitting(np.random.default_rng(5).normal(0, 0.01, (400, 1))) is None
    assert overfitting(np.random.default_rng(5).normal(0, 0.01, (31, 4))) is None
    assert overfitting(np.random.default_rng(5).normal(0, 0.01, (32, 4))) is not None


def test_two_copies_of_a_portfolio_share_their_place() -> None:
    """Neither is above the other, so choosing one of them always lands in the middle."""
    one = np.random.default_rng(6).normal(0, 0.01, (320, 1))
    assert overfitting(np.hstack([one, one])) == 1
