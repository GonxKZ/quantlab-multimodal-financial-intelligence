"""The hidden chain against `statsmodels`, and against its own past."""

from typing import Any

import numpy as np
import pytest
import statsmodels.api as sm

from quantlab.contracts.panel import Mask, Matrix
from quantlab.models.reference._regression import Cube
from quantlab.models.regime import _chain
from quantlab.models.regime._chain import Chain, estimate, walk

BETA = np.array([[-0.6, 0.3], [0.8, 0.6]])  # a constant and one input, for each state
SPREAD, STAY = np.array([0.2, 0.7]), np.array([0.98, 0.95])


def simulated(count: int, length: int = 1000) -> tuple[Cube, Matrix, Mask]:
    """Inputs, series and whether the second state was the one of each session, which nobody sees."""
    rng = np.random.default_rng(2)
    x = np.stack([np.ones((count, length)), rng.standard_normal((count, length))], -1)
    late = np.zeros((count, length), bool)
    for t in range(1, length):
        stays = rng.random(count) < np.where(late[:, t - 1], STAY[1], STAY[0])
        late[:, t] = late[:, t - 1] == stays
    state = late.astype(int)
    noise = np.sqrt(SPREAD)[state] * rng.standard_normal((count, length))
    return x, np.einsum("ntk,ntk->nt", x, BETA[state]) + noise, late


def truth(count: int) -> Chain:
    return Chain(np.tile(BETA, (count, 1, 1)), np.tile(SPREAD, (count, 1)), np.tile(STAY, (count, 1)))


def reference(x: Cube, y: Matrix, n: int) -> Any:
    return sm.tsa.MarkovRegression(y[n], k_regimes=2, trend="n", exog=x[n], switching_variance=True)


def test_the_probabilities_are_the_ones_of_statsmodels() -> None:
    x, y, _ = simulated(3)
    ours = walk(truth(3), x, y)
    late, _ = _chain._backward(truth(3), ours, np.ones_like(y, bool))
    for n in range(3):
        theirs = reference(x, y, n).smooth([STAY[0], 1 - STAY[1], *BETA.T.ravel(), *SPREAD])
        np.testing.assert_allclose(ours.after[n], theirs.filtered_marginal_probabilities[:, 1], atol=1e-9)
        np.testing.assert_allclose(ours.before[n, 1:], theirs.predicted_marginal_probabilities[:-1, 1], atol=1e-9)
        np.testing.assert_allclose(late[n], theirs.smoothed_marginal_probabilities[:, 1], atol=1e-9)
        np.testing.assert_allclose(ours.value[n], theirs.llf, rtol=1e-9)


def test_the_estimation_is_as_likely_as_the_one_of_statsmodels() -> None:
    x, y, late = simulated(4)
    chain, value, smoothed = estimate(x, y)
    for n in range(4):
        theirs = reference(x, y, n).fit(search_reps=10)
        assert value[n] >= theirs.llf - 0.05
    np.testing.assert_allclose(chain.beta.mean(0), BETA, atol=0.1)
    np.testing.assert_allclose(chain.spread.mean(0), SPREAD, rtol=0.2)
    np.testing.assert_allclose(chain.stay.mean(0), STAY, atol=0.02)
    assert ((smoothed > 0.5) == late).mean() > 0.93


def test_what_a_session_says_does_not_change_when_others_come() -> None:
    """With the smoothed probability, which knows how the story ends, the same test fails."""
    x, y, _ = simulated(2, 600)
    chain = truth(2)

    def smoothed(x: Cube, y: Matrix) -> Matrix:
        return _chain._backward(chain, walk(chain, x, y), np.ones_like(y, bool))[0]

    def holds(probability: Any) -> bool:
        whole = probability(x, y)
        return all(np.array_equal(probability(x[:, :end], y[:, :end]), whole[:, :end]) for end in (1, 250, 599))

    assert holds(lambda x, y: walk(chain, x, y).after)
    assert holds(lambda x, y: walk(chain, x, y).before)
    assert not holds(smoothed)


def test_a_walk_can_stop_and_go_on(tmp_path: Any) -> None:
    x, y, _ = simulated(2, 600)
    whole = walk(truth(2), x, y)
    second = walk(truth(2), x[:, 350:], y[:, 350:], whole.before[:, 350])
    np.testing.assert_array_equal(second.before, whole.before[:, 350:])


def test_each_series_gets_the_same_chain_alone_or_in_company() -> None:
    """With one that never moves, one with gaps and one that is almost empty next to it."""
    x, y, _ = simulated(5, 600)
    y[1] = 0.25
    y[2, ::3] = np.nan
    y[3, 30:] = np.nan
    chain, value, _ = estimate(x, y)
    assert np.isfinite(value).all()
    for n in range(5):
        alone, one, _ = estimate(x[[n]], y[[n]])
        np.testing.assert_allclose(one, value[n], rtol=1e-9)
        np.testing.assert_allclose(alone.beta[0], chain.beta[n], atol=1e-7)
        np.testing.assert_allclose(alone.stay[0], chain.stay[n], atol=1e-7)
    np.testing.assert_allclose(np.einsum("tk,jk->tj", x[1], chain.beta[1]), 0.25, atol=1e-6)


def test_a_session_without_a_value_lets_the_chain_go_on() -> None:
    x, y, _ = simulated(1, 300)
    y[0, 200] = np.nan
    said = walk(truth(1), x, y)
    assert said.after[0, 200] == said.before[0, 200]
    leave, stay = 1 - STAY[0], STAY[1]
    assert said.before[0, 201] == pytest.approx(leave * (1 - said.after[0, 200]) + stay * said.after[0, 200])


def test_the_second_state_is_the_one_with_the_larger_values() -> None:
    x, y, _ = simulated(3)
    for sign in (1, -1):
        chain, _, _ = estimate(x, sign * y)
        level = np.einsum("nk,njk->nj", x.mean(1), chain.beta)
        assert (level[:, 1] > level[:, 0]).all()
