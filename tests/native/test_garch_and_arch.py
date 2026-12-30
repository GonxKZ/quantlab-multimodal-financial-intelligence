"""The kernel against `arch`, a library that many people have checked: the same likelihood, and a fit as good.

QUANTLAB_WINDOWS can name a `.npy` file with one window of real returns in each row. Without it, the windows are
invented, with what makes a fit difficult in real ones: levels that change, isolated jumps and falls that weigh more.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from arch import arch_model

from bench import invented
from quantlab import _native
from quantlab.contracts.panel import Matrix

LIKELIHOOD, NEXT = 5, 6  # columns in each row of the answer


@pytest.fixture(scope="module")
def windows() -> Matrix:
    file = os.environ.get("QUANTLAB_WINDOWS")
    return invented(60) if file is None else np.load(Path(file))


@pytest.mark.parametrize("tilted", [False, True], ids=["garch", "gjr"])
def test_a_fit_is_as_good_as_the_one_of_arch(windows: Matrix, *, tilted: bool) -> None:
    """Either both expect the same variance, or the kernel has found something at least as likely."""
    ours = _native.fit_windows(windows, tilted=tilted)
    for window, row in zip(windows, ours, strict=True):
        size = window.std()
        model = arch_model(window / size, mean="Zero", vol="GARCH", p=1, o=int(tilted), q=1, dist="t", rescale=False)
        theirs = model.fit(disp="off", show_warning=False)
        expected = float(theirs.forecast(horizon=1).variance.to_numpy()[-1, 0]) * size**2
        likelihood = -float(theirs.loglikelihood) + len(window) * np.log(size)
        assert abs(row[NEXT] / expected - 1) < 0.05 or row[LIKELIHOOD] <= likelihood + 0.1


def test_both_give_the_same_likelihood() -> None:
    window = np.random.default_rng(1).standard_t(5, 750)
    omega, gain, tilt, beta, nu = 0.05, 0.03, 0.08, 0.88, 7.0
    model = arch_model(window, mean="zero", vol="garch", p=1, o=1, q=1, dist="t", rescale=False)
    theirs = -float(model.fix([omega, gain, tilt, beta, nu]).loglikelihood)
    assert _native.evaluate(window, omega, gain, gain + tilt, beta, nu) == pytest.approx(theirs, rel=1e-9)
