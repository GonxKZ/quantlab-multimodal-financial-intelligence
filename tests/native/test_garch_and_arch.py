"""The likelihood of the kernel is the one of `arch`, a library that many people have checked."""

from types import ModuleType

import numpy as np
import pytest
from arch import arch_model


def test_both_give_the_same_likelihood(native: ModuleType) -> None:
    window = np.random.default_rng(1).standard_t(5, 750)
    omega, gain, tilt, beta, nu = 0.05, 0.03, 0.08, 0.88, 7.0
    model = arch_model(window, mean="zero", vol="garch", p=1, o=1, q=1, dist="t", rescale=False)
    theirs = -float(model.fix([omega, gain, tilt, beta, nu]).loglikelihood)
    assert native.evaluate(window, omega, gain, gain + tilt, beta, nu) == pytest.approx(theirs, rel=1e-9)
