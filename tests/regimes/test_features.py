"""Both features against a definition written another way, and against their own past."""

from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise, product
from types import ModuleType
from typing import cast

import numpy as np
import pytest
from scipy.special import gammaln

from quantlab.contracts.panel import Compact, Matrix, Panel
from quantlab.contracts.tables import TableReader
from quantlab.features.regimes import changepoint, markov
from quantlab.models.regime._chain import estimate


def market(length: int = 900) -> tuple[Matrix, Matrix]:
    """Log variance of a market that goes from one regime to the other, and which one it is in."""
    rng = np.random.default_rng(4)
    late = np.zeros(length)
    for t in range(1, length):
        late[t] = late[t - 1] if rng.random() < 0.98 else 1 - late[t - 1]
    return -9.5 + 1.6 * late + 0.5 * rng.standard_normal(length), late


def test_the_filtered_probability_finds_the_regime() -> None:
    level, late = market()
    said = markov.filtered(level)
    assert np.isnan(said[: markov.EVERY]).all()
    known = said[markov.EVERY :]
    assert np.isfinite(known).all()
    assert ((known > 0.5) == late[markov.EVERY :]).mean() > 0.93


@pytest.mark.parametrize("probability", [markov.filtered, changepoint.young])
def test_a_day_does_not_change_when_more_days_come(probability: Callable[[Matrix], Matrix]) -> None:
    level, _ = market()
    whole = probability(level)
    for end in (252, 253, 400, 504, 505, 899):
        np.testing.assert_array_equal(probability(level[:end]), whole[:end])


def test_the_smoothed_probability_would_not_pass() -> None:
    """The one that `estimate` weighs its regressions with: it knows what came later."""
    level, _ = market(400)

    def smoothed(level: Matrix) -> Matrix:
        return estimate(np.ones((1, len(level), 1)), level[None])[2][0]

    assert not np.allclose(smoothed(level[:300]), smoothed(level)[:300], atol=1e-3)


def test_the_age_of_a_regime_is_the_sum_over_every_possible_story() -> None:
    """With twelve sessions there are 2048 ways of cutting them into regimes: all of them, one by one."""
    level = np.r_[-9.4, -9.1, -9.6, -9.2, -9.3, -7.1, -6.8, -7.2, -7.0, -6.9, -7.3, -9.0]
    change = 1 / changepoint.LASTS

    def evidence(part: Matrix) -> float:
        """Log likelihood of a regime whose mean and spread nobody knows."""
        n = len(part)
        trust, shape = changepoint.TRUST + n, changepoint.SHAPE + n / 2
        far = changepoint.TRUST * n * (part.mean() - changepoint.CENTRE) ** 2 / (2 * trust)
        spread = changepoint.SPREAD + ((part - part.mean()) ** 2).sum() / 2 + far
        return float(
            gammaln(shape)
            - gammaln(changepoint.SHAPE)
            + changepoint.SHAPE * np.log(changepoint.SPREAD)
            - shape * np.log(spread)
            + 0.5 * np.log(changepoint.TRUST / trust)
            - n / 2 * np.log(2 * np.pi)
        )

    said = changepoint.young(level, youngest=3, least=1)
    for end in range(1, len(level) + 1):
        total = recent = 0.0
        for cuts in product((False, True), repeat=end - 1):
            starts = [0, *(t for t, cut in enumerate(cuts, 1) if cut), end]
            log = sum(evidence(level[a:b]) for a, b in pairwise(starts))
            weight = np.exp(log + sum(cuts) * np.log(change) + (end - 1 - sum(cuts)) * np.log(1 - change))
            total += weight
            recent += weight * (end - starts[-2] <= 3)
        assert said[end - 1] == pytest.approx(recent / total, rel=1e-9)


def test_a_new_regime_looks_young_and_then_grows_old() -> None:
    rng = np.random.default_rng(6)
    said = changepoint.young(np.r_[rng.normal(-9.5, 0.6, 300), rng.normal(-7.5, 0.6, 200)])
    assert said[200:300].max() < 0.5
    assert said[302:308].min() > 0.9
    assert said[330:].max() < 0.5
    assert np.isnan(said[: changepoint.LEAST - 1]).all()


def test_beyond_the_oldest_age_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    level, _ = market(600)
    whole = changepoint.young(level)
    monkeypatch.setattr(changepoint, "OLDEST", 400)
    np.testing.assert_allclose(changepoint.young(level), whole, atol=1e-6)


def told(module: ModuleType, panel: Panel) -> Compact:
    ((_, values),) = module.compute(panel, cast("TableReader", None)).items()
    return values


@pytest.mark.parametrize("module", [markov, changepoint])
def test_only_the_market_counts(small_panel: Panel, module: ModuleType) -> None:
    said = told(module, small_panel)
    assert (np.isfinite(said).sum(0) > 400).all()
    assert (said == said[:, [0]]).all(1)[300:].all()
    others = np.where(np.arange(len(small_panel.assets)) == small_panel.market, small_panel.variance, np.nan)
    np.testing.assert_array_equal(told(module, replace(small_panel, variance=others)), said)


@pytest.mark.parametrize("module", [markov, changepoint])
@pytest.mark.parametrize("strange", ["gaps", "zeros", "short", "empty", "constant"])
def test_a_strange_market_breaks_nothing(small_panel: Panel, module: ModuleType, strange: str) -> None:
    variance = small_panel.variance.copy()
    series = variance[:, small_panel.market]
    match strange:
        case "gaps":
            series[::3] = np.nan
        case "zeros":
            series[400:500] = 0
        case "short":
            series[:556] = np.nan
        case "empty":
            series[:] = np.nan
        case _:
            series[:] = 1e-4
    said = told(module, replace(small_panel, variance=variance))
    spoken = said[np.isfinite(said)]
    assert ((spoken >= 0) & (spoken <= 1)).all()
    assert (len(spoken) == 0) == (strange == "empty" or (strange == "short" and module is markov))
