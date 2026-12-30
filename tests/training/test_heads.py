"""What a head says can always be used, whatever the state that it reads."""

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy import integrate, stats

from quantlab.contracts.forecasts import ALPHAS, LEVELS
from quantlab.training import heads
from quantlab.training._tensors import backward, set_seed
from quantlab.training.interfaces import TrainingParams
from quantlab.training.losses import LOSSES

WIDTH = 4
WITH_SHAPE = ("nll_normal", "nll_t", "crps_t", "pinball")
UNHURRIED = settings(deadline=None)  # how long a case takes says how busy the machine is, not whether it is right


def said(head: heads.Head, state: list[float], log_variance: float) -> dict[str, NDArray[np.float64]]:
    """One row, with every horizon the same."""
    with torch.no_grad():
        return head.fields(head(torch.tensor([state]), torch.full((1, 3), log_variance)))


@pytest.mark.parametrize("name", LOSSES)
def test_a_head_starts_without_an_opinion(name: str) -> None:
    head = LOSSES[name].head(WIDTH)
    fields = said(head, [1.0, -2.0, 3.0, 0.5], np.log(4e-4).item())
    assert fields.keys() == head.shapes.keys()
    np.testing.assert_allclose(fields["variance"], 4e-4, rtol=1e-5)
    if name in WITH_SHAPE:
        np.testing.assert_allclose(fields["mean"], 0.0, atol=1e-8)
        np.testing.assert_allclose(fields["quantiles"], -fields["quantiles"][..., ::-1], atol=1e-7)


def test_before_training_the_quantiles_are_the_ones_of_a_normal() -> None:
    fields = said(heads.Quantiles(WIDTH), [0.0] * WIDTH, 0.0)
    np.testing.assert_allclose(fields["quantiles"][0, 0], stats.norm.ppf(LEVELS), atol=1e-5)


@UNHURRIED
@given(
    st.lists(st.floats(-1e6, 1e6, width=32), min_size=WIDTH, max_size=WIDTH),
    st.floats(-40, 10),
    st.integers(0, 2**31),
)
@pytest.mark.parametrize("name", WITH_SHAPE)
def test_no_state_gives_an_impossible_distribution(name: str, state: list[float], size: float, seed: int) -> None:
    """Weights and states far beyond the ones of a healthy fit: the variance exists and the quantiles are in order."""
    head = LOSSES[name].head(WIDTH)
    set_seed(seed)
    for weights in head.parameters():
        torch.nn.init.normal_(weights)
    row, log_variance = torch.tensor([state], requires_grad=True), torch.full((1, 3), size)
    parts = head(row, log_variance)
    fields = head.fields({name: value.detach() for name, value in parts.items()})
    assert all(np.isfinite(values).all() for label, values in fields.items() if label != "degrees")
    assert (np.diff(fields["quantiles"].astype(np.float32), axis=-1) >= 0).all()
    if "degrees" in fields:
        assert (fields["degrees"] > heads.LEAST_DEGREES - 1e-6).all()
        assert (fields["shortfall"] <= fields["quantiles"][..., : len(ALPHAS)]).all()
    loss = LOSSES[name].score(torch.zeros(1, 3), **parts)
    backward(loss.sum())
    assert row.grad is not None
    assert torch.isfinite(loss).all()
    assert torch.isfinite(row.grad).all()


@pytest.mark.parametrize("degrees", [3.0, 8.0])
def test_the_quantiles_and_the_tail_of_a_t_are_its_own(degrees: float) -> None:
    scale = np.sqrt(4e-4 * (degrees - 2) / degrees)
    parts = {"log_variance": np.log(4e-4), "mean": 0.01, "degrees": degrees}
    fields = heads.StudentT(WIDTH).fields({name: torch.full((1, 3), value) for name, value in parts.items()})
    np.testing.assert_allclose(fields["quantiles"][0, 0], stats.t.ppf(LEVELS, degrees, 0.01, scale), rtol=1e-4)
    for place, alpha in enumerate(ALPHAS):
        below, _ = integrate.quad(lambda level: float(stats.t.ppf(level, degrees, 0.01, scale)), 0, alpha)
        assert fields["shortfall"][0, 0, place] == pytest.approx(below / alpha, rel=1e-4)


def test_the_tail_of_a_normal_is_its_own() -> None:
    parts = {"log_variance": torch.zeros(1, 3), "mean": torch.full((1, 3), 0.5)}
    fields = heads.Normal(WIDTH).fields(parts)
    assert np.isinf(fields["degrees"]).all()
    np.testing.assert_allclose(fields["quantiles"][0, 0], stats.norm.ppf(LEVELS, 0.5), rtol=1e-5)
    for place, alpha in enumerate(ALPHAS):
        below, _ = integrate.quad(lambda level: stats.norm.ppf(level, 0.5), 0, alpha)
        assert fields["shortfall"][0, 0, place] == pytest.approx(below / alpha, rel=1e-5)


@UNHURRIED
@given(st.integers(0, 2**31))
def test_the_quantiles_have_the_variance_and_the_mean_that_go_next_to_them(seed: int) -> None:
    """The variance of a network that only learns quantiles is the one that they imply, not a number of its own."""
    head = heads.Quantiles(WIDTH)
    set_seed(seed)
    for weights in head.parameters():
        torch.nn.init.normal_(weights)
    fields = said(head, [0.3, -0.2, 0.1, 0.4], np.log(4e-4).item())
    mean = fields["quantiles"] @ heads.MASS
    spread = ((fields["quantiles"] - mean[..., None]) ** 2) @ heads.MASS
    normal = stats.norm.ppf(LEVELS) ** 2 @ heads.MASS
    np.testing.assert_allclose(fields["mean"], mean, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(spread / normal, fields["variance"], rtol=1e-3)


def test_every_loss_that_can_be_asked_for_exists() -> None:
    assert set(LOSSES) == set(TrainingParams.model_json_schema()["properties"]["loss"]["enum"])
