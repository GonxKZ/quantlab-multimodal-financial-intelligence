"""The kernel on its own: CTest runs this file again on a build with AddressSanitizer and UBSan."""

import numpy as np
import pytest
from scipy.stats import chi2

from quantlab import _native
from quantlab.contracts.panel import Matrix

TRUTH = {"omega": 2e-6, "gain": 0.04, "loss": 0.12, "beta": 0.9, "nu": 6.0}
VALUE, NEXT = 5, 6  # columns of the negative log likelihood and of the next variance in each row of the answer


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


def test_a_fit_is_at_least_as_likely_as_the_truth() -> None:
    windows = simulated(4, 1500)
    for row, window in zip(_native.fit_windows(windows, tilted=True), windows, strict=True):
        assert row[VALUE] <= _native.evaluate(window, **TRUTH) + 1e-6
        assert row[VALUE] == pytest.approx(_native.evaluate(window, *row[:5]))


def test_a_long_series_gives_its_parameters_back() -> None:
    ((omega, gain, loss, beta, nu, *_),) = _native.fit_windows(simulated(1, 30_000), tilted=True)
    assert (gain + loss) / 2 + beta == pytest.approx(0.98, abs=0.01)
    assert gain == pytest.approx(TRUTH["gain"], abs=0.02)
    assert loss == pytest.approx(TRUTH["loss"], abs=0.02)
    assert nu == pytest.approx(TRUTH["nu"], rel=0.15)
    assert omega == pytest.approx(TRUTH["omega"], rel=0.5)


def test_the_truth_is_where_statistics_expects_it() -> None:
    """Twice what the likelihood gains over the real parameters follows a chi squared with one degree for each one.

    So the real ones are inside the 95 % region of 95 windows in a hundred: a worse fit gains less, and shows here.
    """
    windows = simulated(300, 2000)
    gained = [
        2 * (_native.evaluate(window, **TRUTH) - row[VALUE])
        for row, window in zip(_native.fit_windows(windows, tilted=True, threads=2), windows, strict=True)
    ]
    inside = np.mean(np.asarray(gained) < chi2.ppf(0.95, 5))
    assert 0.90 < inside < 0.985
    assert np.mean(gained) == pytest.approx(5, abs=1)


def test_a_series_without_tilt_treats_gains_and_losses_alike() -> None:
    windows = simulated(3, 800)
    plain, tilted = _native.fit_windows(windows, tilted=False), _native.fit_windows(windows, tilted=True)
    np.testing.assert_array_equal(plain[:, 1], plain[:, 2])
    assert (tilted[:, VALUE] <= plain[:, VALUE] + 1e-3).all()


def test_neither_the_threads_nor_the_company_change_a_fit() -> None:
    windows = simulated(5, 600)
    alone = np.concatenate([_native.fit_windows(window[None], tilted=True) for window in windows])
    for threads in (1, 2, 8):
        np.testing.assert_array_equal(_native.fit_windows(windows, tilted=True, threads=threads), alone)


def test_a_window_that_never_moves_gets_no_number() -> None:
    windows = simulated(3, 499)
    windows[1] = 0
    fits = _native.fit_windows(windows, tilted=True)
    assert np.isnan(fits[1]).all()
    np.testing.assert_array_equal(fits[[0, 2]], _native.fit_windows(windows[[0, 2]], tilted=True))


def test_a_session_without_a_price_says_nothing() -> None:
    """The likelihood skips it, and before the first price there is nothing to skip."""
    ((*_, before, _),) = plain = _native.fit_windows(simulated(1, 700), tilted=True)
    late = np.concatenate([np.full(300, np.nan), simulated(1, 700)[0]])
    np.testing.assert_array_equal(_native.fit_windows(late[None], tilted=True), plain)
    omega, gain, loss, beta, nu = plain[0, :5]
    holed = simulated(1, 700)[0]
    holed[::3] = np.nan
    ((*_, value, after, _),) = _native.fit_windows(holed[None], tilted=True)
    assert np.isfinite(value)
    assert after == pytest.approx(before, rel=0.5)  # with a third of the sessions missing, it is about the same series
    tail = np.append(simulated(1, 700)[0], np.nan)
    assert _native.evaluate(tail, omega, gain, loss, beta, nu) == pytest.approx(plain[0, VALUE])


@pytest.mark.parametrize(
    ("shape", "options", "message"),
    [
        ((300,), {}, "two dimensions"),
        ((2, 0), {}, "empty"),
        ((2, 300), {"threads": 0}, "thread"),
        ((2, 300), {"starts": 0}, "start"),
    ],
)
def test_a_call_that_makes_no_sense_is_refused(shape: tuple[int, ...], options: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _native.fit_windows(np.full(shape, 0.01), tilted=False, **options)


@pytest.mark.parametrize("shape", [(0,), (2, 300)])
def test_a_likelihood_is_of_one_window(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="one row"):
        _native.evaluate(np.full(shape, 0.01), **TRUTH)


def test_no_window_at_all_gives_an_empty_answer() -> None:
    assert _native.fit_windows(np.empty((0, 300)), tilted=False).shape == (0, 8)
