"""Each loss against its own formula, worked out with other libraries or by integrating."""

import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate, stats
from torch import Tensor

from quantlab.contracts.forecasts import LEVELS
from quantlab.evaluation import losses as scores
from quantlab.training import losses

SIZES = st.floats(1e-7, 1.0)
UNHURRIED = settings(deadline=None)  # how long a case takes says how busy the machine is, not whether it is right
CASES = [
    (0.0, 1.0, 4.0),
    (0.03, 4e-4, 2.6),
    (-0.05, 1e-4, 8.0),
    (0.2, 4e-4, 30.0),
    (-0.01, 1.0, 2.1),
    (3.0, 0.5, 200.0),
]


def numbers(*values: float) -> Tensor:
    return torch.tensor(values, dtype=torch.float64)


def bell(variance: float, degrees: float) -> tuple[float, float]:
    """Degrees and scale of the Student t with that variance, as other libraries want them."""
    return degrees, math.sqrt(variance * (degrees - 2) / degrees)


def test_the_three_losses_in_logarithms_are_the_ones_of_their_formulas() -> None:
    seen, said = numbers(0.5, 3.0, -1.0), numbers(0.0, 1.0, -1.0)
    torch.testing.assert_close(losses.mse_log(seen, said), numbers(0.25, 4.0, 0.0))
    torch.testing.assert_close(losses.mae_log(seen, said), numbers(0.5, 2.0, 0.0))
    torch.testing.assert_close(losses.huber_log(seen, said), numbers(0.125, 1.5, 0.0))


@UNHURRIED
@given(SIZES, SIZES)
def test_qlike_is_the_one_that_scores(seen: float, said: float) -> None:
    ours = losses.qlike(numbers(seen), numbers(math.log(said)))
    np.testing.assert_allclose(ours.numpy(), scores.qlike(np.array([seen]), np.array([said])), rtol=1e-9)


@UNHURRIED
@given(SIZES, SIZES)
def test_the_likelihood_of_a_normal_without_a_mean_is_half_of_qlike_and_a_constant(seen: float, said: float) -> None:
    """With the observed variance where the square of the return goes, both order any two forecasts in the same way."""
    log_variance = numbers(math.log(said))
    likelihood = losses.nll_normal(numbers(math.sqrt(seen)), log_variance, numbers(0.0))
    half = losses.qlike(numbers(seen), log_variance) / 2
    np.testing.assert_allclose((likelihood - half).numpy(), math.log(2 * math.pi) / 2, rtol=1e-6)


@pytest.mark.parametrize(("seen", "variance", "degrees"), CASES)
def test_a_likelihood_is_minus_the_logarithm_of_its_density(seen: float, variance: float, degrees: float) -> None:
    mean, log_variance = 0.01, numbers(math.log(variance))
    normal = losses.nll_normal(numbers(seen), log_variance, numbers(mean)).item()
    assert normal == pytest.approx(-stats.norm.logpdf(seen, mean, math.sqrt(variance)), rel=1e-9)
    student = losses.nll_t(numbers(seen), log_variance, numbers(mean), numbers(degrees)).item()
    shape, scale = bell(variance, degrees)
    assert student == pytest.approx(-stats.t.logpdf(seen, shape, mean, scale), rel=1e-9)


@pytest.mark.parametrize("degrees", [4.5, 12.0])
def test_the_density_of_the_t_has_the_variance_that_it_says(degrees: float) -> None:
    def density(x: float) -> float:
        return math.exp(-losses.nll_t(numbers(x), numbers(math.log(0.5)), numbers(0.1), numbers(degrees)).item())

    whole, _ = integrate.quad(density, -math.inf, math.inf)
    spread, _ = integrate.quad(lambda x: (x - 0.1) ** 2 * density(x), -math.inf, math.inf)
    assert (whole, spread) == (pytest.approx(1.0, rel=1e-6), pytest.approx(0.5, rel=1e-4))


@pytest.mark.parametrize(("seen", "variance", "degrees"), CASES)
def test_the_crps_of_the_t_is_the_area_between_two_distributions(seen: float, variance: float, degrees: float) -> None:
    shape, scale = bell(variance, degrees)
    below, _ = integrate.quad(lambda y: stats.t.cdf(y, shape, 0.01, scale) ** 2, -math.inf, seen)
    above, _ = integrate.quad(lambda y: stats.t.sf(y, shape, 0.01, scale) ** 2, seen, math.inf)
    ours = losses.crps_t(numbers(seen), numbers(math.log(variance)), numbers(0.01), numbers(degrees)).item()
    assert ours == pytest.approx(below + above, rel=1e-5)


@UNHURRIED
@given(st.floats(-1e3, 1e3), st.floats(2.05, 1e4))
def test_the_distribution_of_the_t_is_right_from_one_tail_to_the_other(z: float, degrees: float) -> None:
    ours = losses.central_mass(numbers(z), numbers(degrees)).item()
    assert ours == pytest.approx(2 * stats.t.cdf(z, degrees) - 1, abs=1e-8)


@UNHURRIED
@given(st.lists(st.floats(-0.3, 0.3), min_size=len(LEVELS), max_size=len(LEVELS)), st.floats(-0.3, 0.3))
def test_pinball_is_the_quantile_loss_done_by_hand(values: list[float], seen: float) -> None:
    said = sorted(values)
    by_hand = [
        level * (seen - q) if seen >= q else (1 - level) * (q - seen) for level, q in zip(LEVELS, said, strict=True)
    ]
    ours = losses.pinball(numbers(seen), quantiles=numbers(*said)[None])
    assert ours.item() == pytest.approx(sum(by_hand) / len(LEVELS), abs=1e-12)


@pytest.mark.parametrize("name", ["nll_normal", "nll_t", "crps_t"])
@pytest.mark.parametrize(("seen", "variance", "degrees"), CASES)
def test_the_gradient_is_the_slope_of_the_loss(name: str, seen: float, variance: float, degrees: float) -> None:
    said = [numbers(value).requires_grad_() for value in (math.log(variance), 0.02, degrees)]

    def score(*parts: Tensor) -> Tensor:
        return losses.LOSSES[name].score(numbers(seen), *parts)

    assert torch.autograd.gradcheck(score, said[:2] if name == "nll_normal" else said, atol=1e-5)
