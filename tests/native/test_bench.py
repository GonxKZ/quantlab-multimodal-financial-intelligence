"""The benchmark compares ways of doing the same thing, and says what the machine was doing."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import approx_fprime

import bench
from quantlab import _native

SETTINGS = (-2.5, 3.2, -2.0, 0.6, -4.5)


@pytest.mark.parametrize("model", ["garch", "gjr"])
def test_scipy_minimises_the_likelihood_of_the_kernel(model: bench.Model) -> None:
    window = bench.invented(1)[0]
    size = float(np.sqrt(np.mean(window**2)))

    def value(p: bench.Series) -> float:
        return bench.scipy_likelihood(p, window / size, model, exact=False)[0]

    omega, a, b, tilt, tail = np.exp(SETTINGS[0]), *(1 / (1 + np.exp(-np.array(SETTINGS[1:]))))
    shocks, share = 0.99999 * a * b, tilt if model == "gjr" else 0.5
    theirs = _native.evaluate(
        window / size, omega, 2 * shocks * (1 - share), 2 * shocks * share, 0.99999 * a - shocks, 2.05 + 497.95 * tail
    )
    assert value(np.array(SETTINGS)) == pytest.approx(theirs, rel=1e-10)
    exact = bench.scipy_likelihood(np.array(SETTINGS), window / size, model, exact=True)[1]
    np.testing.assert_allclose(exact, approx_fprime(np.array(SETTINGS), value, 1e-6), rtol=1e-3, atol=1e-3)


def test_a_short_run_says_who_is_faster_and_how_the_machine_was(tmp_path: Path) -> None:
    file = tmp_path / "result/garch.json"
    assert bench.main(["--count", "3", "--output", str(file)]) == 0
    result = json.loads(file.read_text(encoding="utf-8"))
    assert result["windows"] == 3
    assert not result["real"]
    assert set(result["machine"]["before"]) == {"load", "mhz", "watts"}
    for model in result["models"].values():
        assert set(model) == set(bench.METHODS)
        assert model["kernel"]["times_the_kernel"] == 1
        assert model["kernel"]["windows_a_tenth_worse_than_the_best"] == 0
        assert model["arch"]["times_the_kernel"] > 1
