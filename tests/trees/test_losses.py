"""What each loss looks for, on numbers whose answer is known."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import optimize, stats

from quantlab.contracts.models import FitWindow, Precision, Runtime
from quantlab.contracts.panel import HORIZONS, Compact, Matrix, Panel
from quantlab.evaluation.losses import qlike
from quantlab.models.trees import catboost, lightgbm, quantile_forest, xgboost
from quantlab.models.trees._pooled import GRID, SLICES, Pooled, PooledParams

WHOLE: dict[str, Any] = {"trees": 400, "learning_rate": 0.1, "row_share": 1, "column_share": 1}
GAMMAS: dict[str, Callable[[], Any]] = {
    "xgboost": lambda: xgboost.XGBoost(xgboost.Params(**WHOLE, least_rows=1), 1),
    "lightgbm": lambda: lightgbm.LightGBM(lightgbm.Params(**WHOLE, least_rows=1), 1),
    "catboost": lambda: catboost.CatBoost(catboost.Params(**WHOLE, shrinkage=0), 1),
}


@pytest.fixture(scope="module")
def groups() -> tuple[Compact, Matrix, Matrix]:
    """Four groups with a known variance, from half to twenty times the usual one, and a day of returns of each."""
    rng = np.random.default_rng(0)
    truth = np.asarray([0.5, 1.0, 4.0, 20.0])
    group = rng.integers(4, size=8000)
    returns = np.sqrt(truth[group]) * rng.standard_t(5, 8000) * np.sqrt(3 / 5)
    return group[:, None].astype(np.float32), returns**2, truth


@pytest.mark.parametrize("name", GAMMAS)
def test_the_loss_of_the_variance_finds_the_same_as_qlike(groups: tuple[Compact, Matrix, Matrix], name: str) -> None:
    """That is the mean of each group. An absolute error or a logarithm would find something much lower."""
    x, y, truth = groups
    library = GAMMAS[name]()
    said = library.answer(library.fit(x, y, 0), np.arange(4, dtype=np.float32)[:, None])[:, 0]
    for group in range(4):
        seen = y[x[:, 0] == group]

        def loss(expected: float, seen: NDArray[np.float64] = seen) -> float:
            return float(qlike(seen, np.full(len(seen), expected)).mean())

        best = optimize.minimize_scalar(loss, bounds=(0.01, 100), method="bounded", options={"xatol": 1e-9})
        assert best.x == pytest.approx(seen.mean(), rel=1e-4)
        assert said[group] == pytest.approx(best.x, rel=1e-3)
        assert said[group] == pytest.approx(truth[group], rel=0.12)  # two thousand squares of a Student t
        assert np.median(seen) < 0.5 * said[group]


def test_catboost_has_no_gamma_and_stops_just_before(groups: tuple[Compact, Matrix, Matrix]) -> None:
    """The day that it accepts a power of 2, `LOSS` can say so."""
    x, y, _ = groups
    model = catboost.library.CatBoostRegressor(
        loss_function="Tweedie:variance_power=2", iterations=1, allow_writing_files=False, silent=True
    )
    with pytest.raises(catboost.library.CatBoostError, match="variance_power < 2"):
        model.fit(x, y)


class Known:
    """A library that already knows the answer: a Student t with `degrees`, whatever it is asked."""

    precision: Precision = "float64"

    def __init__(self, degrees: float, order: tuple[int, ...] = tuple(range(len(GRID)))) -> None:
        self.quantiles = stats.t(degrees).ppf(GRID)[list(order)]

    def fit(self, x: Compact, y: Matrix, seed: int) -> None: ...

    def answer(self, model: None, x: Compact) -> Matrix:
        return np.tile(self.quantiles, (len(x), 1))

    def leaves(self, model: None) -> int:
        return 0

    def write(self, model: None, place: Path) -> None: ...

    def read(self, place: Path) -> None: ...


def shortfall(degrees: float, level: float) -> float:
    """Exact mean of a Student t below its quantile, by integration."""
    law = stats.t(degrees)
    return float(law.expect(ub=law.ppf(level), conditional=True))


@pytest.mark.parametrize(("degrees", "misses"), [(5, 0.03), (10, 0.02), (1e6, 0.01)])
def test_five_slices_give_the_expected_shortfall(panel: Panel, degrees: float, misses: float) -> None:
    model = Pooled[None](PooledParams(target="quantiles"), Known(degrees))
    model.fit(panel.until(499), FitWindow(0, 499), HORIZONS, 0)
    said = model.predict(panel.until(500), np.arange(500, 501))
    assert said.quantiles is not None
    assert said.shortfall is not None
    at = said.quantiles[0, 0, 0, 1] / stats.t(degrees).ppf(0.025)  # volatility that the model expects
    assert said.shortfall[0, 0, 0, 1] / at == pytest.approx(shortfall(degrees, 0.025), rel=misses)
    assert said.shortfall[0, 0, 0, 0] / at == pytest.approx(shortfall(degrees, 0.01), rel=2 * misses)


def test_levels_that_cross_are_put_in_order(panel: Panel) -> None:
    straight, crossed = (
        Pooled[None](PooledParams(target="quantiles"), Known(5, order))
        for order in (tuple(range(len(GRID))), (1, 0, *range(2, 18), 19, 18))
    )
    answers: list[Any] = []
    for model in (straight, crossed):
        model.fit(panel.until(499), FitWindow(0, 499), HORIZONS, 0)
        answers.append(model.predict(panel.until(500), np.arange(500, 501)))
    np.testing.assert_array_equal(answers[0].quantiles, answers[1].quantiles)
    np.testing.assert_array_equal(answers[0].shortfall, answers[1].shortfall)


def test_a_forest_learns_the_tail_of_a_known_law() -> None:
    """Half of the days are twice as agitated, and the variable says which ones."""
    rng = np.random.default_rng(0)
    x = rng.integers(2, size=(40_000, 1)).astype(np.float32)
    y = (1 + x[:, 0]) * rng.standard_t(5, len(x))
    forest = quantile_forest.QuantileForest(
        quantile_forest.SPEC.params(target="quantiles", trees=50, least_rows=1000, column_share=1), 1
    )
    said = forest.answer(forest.fit(x, y, 0), np.asarray([[0], [1]], np.float32))
    worst = said[:, [GRID.index(level) for level in SLICES]].mean(1)
    np.testing.assert_allclose(worst, [shortfall(5, 0.025), 2 * shortfall(5, 0.025)], rtol=0.08)
    tenth = float(stats.t(5).ppf(0.1))
    np.testing.assert_allclose(said[:, GRID.index(0.1)], [tenth, 2 * tenth], rtol=0.05)


def test_runtime_has_one_thread_by_default() -> None:
    assert Runtime().threads == 1
