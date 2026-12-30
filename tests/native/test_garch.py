"""The kernel on its own: CTest runs this file again on a build with AddressSanitizer and UBSan."""

from types import ModuleType

import numpy as np
import pytest

from quantlab.contracts.panel import Matrix

TRUTH = {"omega": 2e-6, "gain": 0.04, "loss": 0.12, "beta": 0.9, "nu": 6.0}
VALUE = 5  # column of the negative log likelihood in each row of the answer


def simulated(windows: int, length: int) -> Matrix:
    """Returns of a GJR process with Student t errors, and a hundred sessions thrown away at the start."""
    rng = np.random.default_rng(0)
    nu = TRUTH["nu"]
    shocks = rng.standard_t(nu, (windows, length + 100)) * np.sqrt((nu - 2) / nu)
    variance, returns = np.full(windows, 1e-4), np.empty_like(shocks)
    for t in range(shocks.shape[1]):
        returns[:, t] = np.sqrt(variance) * shocks[:, t]
        weight = np.where(returns[:, t] < 0, TRUTH["loss"], TRUTH["gain"])
        variance = TRUTH["omega"] + weight * returns[:, t] ** 2 + TRUTH["beta"] * variance
    return returns[:, 100:]


def test_a_fit_is_at_least_as_likely_as_the_truth(native: ModuleType) -> None:
    windows = simulated(4, 1500)
    for row, window in zip(native.fit_windows(windows, tilted=True), windows, strict=True):
        assert row[VALUE] <= native.evaluate(window, **TRUTH) + 1e-6
        assert row[VALUE] == pytest.approx(native.evaluate(window, *row[:5]))


def test_a_long_series_gives_its_parameters_back(native: ModuleType) -> None:
    ((omega, gain, loss, beta, nu, *_),) = native.fit_windows(simulated(1, 30_000), tilted=True)
    assert (gain + loss) / 2 + beta == pytest.approx(0.98, abs=0.01)
    assert gain == pytest.approx(TRUTH["gain"], abs=0.02)
    assert loss == pytest.approx(TRUTH["loss"], abs=0.02)
    assert nu == pytest.approx(TRUTH["nu"], rel=0.15)
    assert omega == pytest.approx(TRUTH["omega"], rel=0.5)


def test_a_series_without_tilt_treats_gains_and_losses_alike(native: ModuleType) -> None:
    windows = simulated(3, 800)
    plain, tilted = native.fit_windows(windows, tilted=False), native.fit_windows(windows, tilted=True)
    np.testing.assert_array_equal(plain[:, 1], plain[:, 2])
    assert (tilted[:, VALUE] <= plain[:, VALUE] + 1e-3).all()


def test_neither_the_threads_nor_the_company_change_a_fit(native: ModuleType) -> None:
    windows = simulated(5, 600)
    alone = np.concatenate([native.fit_windows(window[None], tilted=True) for window in windows])
    for threads in (1, 2, 8):
        np.testing.assert_array_equal(native.fit_windows(windows, tilted=True, threads=threads), alone)


@pytest.mark.parametrize(
    ("shape", "options", "message"),
    [
        ((300,), {}, "two dimensions"),
        ((2, 0), {}, "empty"),
        ((2, 300), {"threads": 0}, "thread"),
        ((2, 300), {"starts": 0}, "start"),
    ],
)
def test_a_call_that_makes_no_sense_is_refused(
    native: ModuleType, shape: tuple[int, ...], options: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        native.fit_windows(np.full(shape, 0.01), tilted=False, **options)


def test_no_window_at_all_gives_an_empty_answer(native: ModuleType) -> None:
    assert native.fit_windows(np.empty((0, 300)), tilted=False).shape == (0, 8)
