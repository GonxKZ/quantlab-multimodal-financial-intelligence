"""What the loop does with its settings, with the machine that it is given and with a fit that goes wrong."""

from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from quantlab import models, provenance
from quantlab.contracts.forecasts import FIELDS, Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, Runtime, Strict
from quantlab.contracts.panel import HORIZONS, Panel, future_variance
from quantlab.errors import ConfigError
from quantlab.models.reference import ewma
from quantlab.training.forecaster import NeuralForecaster, network_model
from quantlab.training.interfaces import STEPS, Batch, Network, NetworkSpec, Sizes, TrainingParams
from quantlab.training.losses import LOSSES

WINDOW, LATER = FitWindow(0, 400), np.arange(401, 420)
OTHER = {  # a value of each setting that is not the one of the smallest network
    "context": 22,
    "batch": 128,
    "epoch_windows": 512,
    "epochs": 1,
    "patience": 1,
    "optimizer": "sgd",
    "learning_rate": 1e-3,
    "weight_decay": 1.0,
    "schedule": "constant",
    "warmup": 0.5,
    "clip": 1e-3,
    "loss": "pinball",
}


SHORT = {"learning_rate": 0.01, "schedule": "constant", "epochs": 4}


def gru(training: Mapping[str, object] | None = None, **settings: object) -> NeuralForecaster[Strict]:
    """The smallest recurrent network, with some settings changed."""
    spec = models.get("neural.gru")
    usual = spec.smoke.training.model_dump()
    asked = {"network": {"width": 8}, "training": usual | dict(training or {}), **settings}
    return cast("NeuralForecaster[Strict]", spec.build(asked, Runtime()))


def fitted(panel: Panel, training: Mapping[str, object] | None = None, seed: int = 0) -> tuple[FitReport, Forecast]:
    model = gru(training)
    report = model.fit(panel.until(WINDOW.last), WINDOW, HORIZONS, seed)
    return report, model.predict(panel.until(int(LATER[-1])), LATER)


def test_a_network_takes_no_more_threads_than_it_is_given() -> None:
    spec = models.get("neural.gru")
    for threads in (2, 1):
        spec.create(spec.smoke, Runtime(threads=threads))
        assert torch.get_num_threads() == threads


def test_a_fit_says_how_it_was_made(small_panel: Panel) -> None:
    report, _ = fitted(small_panel)
    known = np.isfinite(future_variance(small_panel.until(400), 21).value) & small_panel.members[:401]
    assert report.details == {"windows": int(known[21:].sum()), "steps": 8, "epoch": 2, "diverged": False}
    assert {name: len(values) for name, values in report.curves.items()} == {"loss": 2, "gradient": 8}
    assert min(report.curves["gradient"]) > 0
    assert (report.precision, report.deterministic) == ("float32", True)


def test_a_fit_that_can_stop_says_how_it_was_judged(small_panel: Panel) -> None:
    usual, _ = fitted(small_panel)
    report, _ = fitted(small_panel, {"patience": 1})
    assert report.details.keys() == usual.details.keys()
    assert report.curves.keys() == {"loss", "gradient", "held_out"}
    assert len(report.curves["held_out"]) == len(report.curves["loss"]) + 1  # it is judged before it learns anything
    kept = report.details["epoch"]
    assert isinstance(kept, int)
    assert report.curves["held_out"][kept] == min(report.curves["held_out"])
    windows, fewer = usual.details["windows"], report.details["windows"]
    assert isinstance(windows, int)
    assert isinstance(fewer, int)
    assert 0 < fewer < windows * 0.9


def test_the_loop_follows_each_setting(small_panel: Panel) -> None:
    """A run writes down its settings. One that changes nothing would leave a record that is not true."""
    assert OTHER.keys() == TrainingParams.model_fields.keys()
    usual = fitted(small_panel)[0].curves["gradient"]
    assert usual == fitted(small_panel)[0].curves["gradient"]
    changed = {name: fitted(small_panel, {name: value})[0].curves["gradient"] for name, value in OTHER.items()}
    assert [name for name, curve in changed.items() if curve == usual] == []


def test_a_gradient_that_is_not_clipped_is_the_same_as_one_with_room_to_spare(small_panel: Panel) -> None:
    free, wide = (fitted(small_panel, {"clip": clip})[0] for clip in (0, 1e9))
    assert free.curves == wide.curves


@pytest.mark.parametrize(
    ("network", "asked"),
    [
        ("gru", {"slow": {"macro": ["macro."]}}),
        ("gru", {"texts": "headline"}),
        ("nbeats", {"channels": ["market."]}),
        ("patchtst", {"channels": ["market."]}),
    ],
)
def test_a_network_refuses_what_it_does_not_read(network: str, asked: dict[str, object]) -> None:
    with pytest.raises(ConfigError, match=f"{network} does not read these settings: {next(iter(asked))}"):
        models.get(f"neural.{network}").build(asked, Runtime())


class Asking(Strict):
    width: int


class Still(Network):
    """It never learns: its weights take no part in what it says."""

    def __init__(self, params: Asking, sizes: Sizes) -> None:
        super().__init__()
        self.width = params.width
        self.unused = nn.Parameter(torch.ones(1))

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        flat = self.unused * 0
        return flat.expand(len(batch.history), STEPS), flat.expand(len(batch.history), self.width)


def test_a_network_needs_no_settings_when_all_of_them_have_a_default() -> None:
    assert models.get("neural.gru").build({}, Runtime()) is not None
    card = ModelCard(name="still", family="neural", summary="It never learns")
    spec = network_model(NetworkSpec(card=card, params=Asking, build=Still, smoke=Asking(width=1)))
    with pytest.raises(ValueError, match=r"network\.width"):
        spec.build({}, Runtime())


def test_a_fit_that_breaks_goes_back_to_its_last_good_weights(small_panel: Panel) -> None:
    violent = {"optimizer": "sgd", "learning_rate": 1e30, "clip": 0, "schedule": "constant", "epochs": 5}
    report, forecast = fitted(small_panel, violent)
    model = ewma.Ewma(ewma.Params(), Runtime())
    model.fit(small_panel, WINDOW, HORIZONS, seed=0)
    average = model.predict(small_panel, LATER).variance
    assert (report.details["diverged"], report.details["epoch"], len(report.curves["loss"])) == (True, 0, 1)
    assert forecast.variance is not None
    assert average is not None
    np.testing.assert_allclose(forecast.variance, average, rtol=1e-5)


@pytest.mark.parametrize("loss", LOSSES)
def test_every_loss_gives_the_quantities_of_its_head(small_panel: Panel, loss: str, tmp_path: Path) -> None:
    """And a stored model says the same as before, bit by bit, also in what the head adds."""
    model = gru({"loss": loss})
    model.fit(small_panel.until(400), WINDOW, HORIZONS, seed=0)
    forecast = model.predict(small_panel.until(419), LATER)
    model.save(tmp_path)
    again = models.get("neural.gru").read(tmp_path, Runtime()).predict(small_panel.until(419), LATER)
    given = {name for name in FIELDS if getattr(forecast, name) is not None}
    assert given == LOSSES[loss].head.shapes.keys()
    members = small_panel.members[LATER]
    for field in fields(forecast):
        one, two = getattr(forecast, field.name), getattr(again, field.name)
        np.testing.assert_array_equal(one, two)
        if field.name in given:
            assert not np.isnan(one[members]).any()


def test_who_learns_logarithms_answers_with_a_mean(small_panel: Panel) -> None:
    """exp(m + s^2 / 2), with the errors of its own fit. The median alone falls short of what happens on average."""
    panel, origins = small_panel.until(400), np.arange(21, 380)
    seen = np.stack([future_variance(panel, h).value[origins] for h in HORIZONS], -1)
    use = panel.members[origins] & np.isfinite(seen).all(-1)
    model = gru(SHORT | {"loss": "mse_log"})
    model.fit(panel, WINDOW, HORIZONS, seed=0)
    ratios = list[NDArray[np.float64]]()
    for owed in (model.head.owed.clone(), torch.zeros(3)):
        model.head.owed.copy_(owed)
        said = model.predict(panel, origins).variance
        assert said is not None
        ratios.append((seen[use] / said[use]).mean(0))
    mean, median = ratios
    assert (median > 1).all()
    assert (np.abs(mean - 1) < np.abs(median - 1)).all()


def test_a_day_without_a_forecast_to_correct_has_no_answer(small_panel: Panel) -> None:
    model = gru({"loss": "nll_t"})
    model.fit(small_panel.until(400), WINDOW, HORIZONS, seed=0)
    early = model.predict(small_panel.until(5), np.array([5]))  # fewer sessions than the network reads
    assert early.quantiles is not None
    assert early.quantiles.shape == (1, len(small_panel.assets), 3, 15)
    assert all(np.isnan(getattr(early, name)).all() for name in FIELDS)


def test_who_is_not_in_the_universe_teaches_nothing(small_panel: Panel) -> None:
    company = np.arange(len(small_panel.assets)) == 2
    without = replace(small_panel, rank=np.where(company, 0, small_panel.rank).astype(np.int16))
    wild = replace(without, variance=np.where(company, small_panel.variance * 50, small_panel.variance))
    assert fitted(wild)[0].curves == fitted(without)[0].curves != fitted(small_panel)[0].curves


@pytest.mark.gpu
def test_a_run_on_the_card_says_its_name_and_its_memory() -> None:
    used = torch.zeros(2**20, device="cuda")
    machine = provenance.hardware(Runtime(device="cuda"))
    assert machine.gpu == torch.cuda.get_device_name()
    assert machine.driver
    assert machine.peak_gpu_mib is not None
    assert machine.peak_gpu_mib >= used.nbytes / 2**20


@pytest.mark.gpu
@pytest.mark.parametrize("loss", ["qlike", "crps_t", "pinball"])
def test_the_card_and_the_processor_almost_agree(small_panel: Panel, loss: str) -> None:
    """The weights are drawn on the processor and the batches on the card, so only what is untrained is comparable."""
    answers = list[Forecast]()
    for device in ("cpu", "cuda"):
        spec = models.get("neural.gru")
        training = spec.smoke.training.model_copy(update={"epochs": 0, "loss": loss})
        model = spec.create(spec.smoke.model_copy(update={"training": training}), Runtime(device=device))
        model.fit(small_panel.until(400), WINDOW, HORIZONS, seed=0)
        answers.append(model.predict(small_panel.until(419), LATER))
    for name in LOSSES[loss].head.shapes:
        np.testing.assert_allclose(getattr(answers[0], name), getattr(answers[1], name), rtol=1e-5, atol=1e-7)
