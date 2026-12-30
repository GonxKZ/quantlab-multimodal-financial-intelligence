"""The regressions of every asset at once, against the ones that SciPy finds one by one."""

import numpy as np
import pytest
from scipy.optimize import minimize

from quantlab.contracts.panel import Matrix
from quantlab.models.reference._regression import MOST, Cube, least_qlike, least_squares, usable


def exercise(rows: int = 800) -> tuple[Cube, Matrix]:
    """Five assets with the inputs of a Log-HAR and outcomes with jumps; the third never moves, the fourth has gaps."""
    rng = np.random.default_rng(3)
    x = np.stack([np.ones((5, rows)), *rng.normal(-9, 1, (3, 5, rows))], -1)
    expected = np.exp(-1.5 + x[..., 1:] @ [0.3, 0.3, 0.25])
    outcome = expected * rng.gamma(0.8, 1 / 0.8, (5, rows)) * np.where(rng.random((5, rows)) < 0.005, 80, 1)
    x[2, :, 1:], outcome[2] = -9, np.exp(-9)
    outcome[3, ::3] = np.nan
    return x, outcome


def cost(beta: Matrix, x: Matrix, outcome: Matrix) -> float:
    """QLIKE, going on as a straight line where a session has moved more than `MOST` times what was expected."""
    log = x @ beta
    ratio = outcome * np.exp(-log)
    corner = np.log(np.maximum(outcome, 1e-300) / MOST)  # the forecast where the ratio is exactly that
    return float(np.mean(np.where(ratio <= MOST, log + ratio, corner + MOST - (MOST - 1) * (log - corner))))


def test_a_variance_fitted_by_qlike_is_the_minimum_of_qlike() -> None:
    x, outcome = exercise()
    whole, y, use = usable(x, np.log(outcome))
    start = least_squares(whole, y)
    found = least_qlike(whole, np.where(use, outcome, 0), use, start)
    for n in range(len(x)):
        rows = use[n]
        best = minimize(
            cost,
            start[n],
            (x[n, rows], outcome[n, rows]),
            "Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 20_000, "maxfev": 20_000},
        )
        assert cost(found[n], x[n, rows], outcome[n, rows]) <= best.fun + 1e-6
        assert n == 2 or cost(start[n], x[n, rows], outcome[n, rows]) > best.fun + 1e-3, "there was something to gain"


def test_a_weight_counts_as_many_times_as_the_row_is_repeated() -> None:
    x, outcome = exercise(200)
    whole, y, use = usable(x, np.log(outcome))
    times = np.random.default_rng(0).integers(0, 4, use.shape)
    weighted = least_squares(whole, y, np.where(use, times, 0).astype(float))
    for n in range(len(x)):
        repeated = np.repeat(np.flatnonzero(use[n]), times[n, use[n]])
        expected = np.linalg.lstsq(whole[n, repeated], y[n, repeated])[0]
        np.testing.assert_allclose(whole[n] @ weighted[n], whole[n] @ expected, atol=1e-6)


@pytest.mark.parametrize("n", [0, 2, 3])
def test_the_company_does_not_change_a_regression(n: int) -> None:
    x, outcome = exercise()
    whole, y, use = usable(x, np.log(outcome))
    together = least_qlike(whole, np.where(use, outcome, 0), use, least_squares(whole, y))[n]
    one = slice(n, n + 1)
    alone = least_qlike(whole[one], np.where(use, outcome, 0)[one], use[one], least_squares(whole[one], y[one]))[0]
    np.testing.assert_allclose(x[n, use[n]] @ together, x[n, use[n]] @ alone, atol=1e-9)
