"""What the loop does with the machine that it is given."""

import numpy as np
import pytest
import torch

from quantlab import models, provenance
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Panel
from quantlab.errors import ConfigError
from quantlab.training.forecaster import daily_path
from quantlab.training.interfaces import TrainingParams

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


def test_a_network_takes_no_more_threads_than_it_is_given() -> None:
    spec = models.get("neural.gru")
    for threads in (2, 1):
        spec.create(spec.smoke, Runtime(threads=threads))
        assert torch.get_num_threads() == threads


def test_a_fit_says_how_it_was_made(small_panel: Panel) -> None:
    spec = models.get("neural.gru")
    report = spec.create(spec.smoke, Runtime()).fit(small_panel, FitWindow(0, 400), HORIZONS, seed=0)
    assert report.details.keys() == {"windows", "steps"}
    assert len(report.curves["loss"]) == spec.smoke.training.epochs
    assert (report.precision, report.deterministic) == ("float32", True)


def test_the_loop_follows_each_setting_or_refuses_it(small_panel: Panel) -> None:
    """A run writes down its settings. One that changes nothing would leave a record that is not true."""
    spec = models.get("neural.gru")

    def curve(**changes: object) -> tuple[float, ...]:
        training = spec.smoke.training.model_copy(update=changes)
        model = spec.create(spec.smoke.model_copy(update={"training": training}), Runtime())
        return model.fit(small_panel, FitWindow(0, 400), HORIZONS, seed=0).curves["loss"]

    assert OTHER.keys() == TrainingParams.model_fields.keys()
    usual, ignored = curve(), list[str]()
    for name, value in OTHER.items():
        try:
            if curve(**{name: value}) == usual:
                ignored.append(name)
        except ConfigError as error:
            assert name in str(error)  # noqa: PT017 - some settings are followed and others are refused
    assert ignored == []


@pytest.mark.parametrize("asked", [{"channels": ["market"]}, {"slow": {"macro": ["macro"]}}, {"texts": "headline"}])
def test_a_network_does_not_ignore_what_it_should_read(asked: dict[str, object]) -> None:
    with pytest.raises(ConfigError, match=next(iter(asked))):
        models.get("neural.gru").build({"network": {"width": 8}, **asked}, Runtime())


def test_the_path_of_a_forecast_adds_up_to_it() -> None:
    whole = np.array([[1.0, 5.0, 21.0], [3.0, 7.0, 20.0]])
    path = np.exp(daily_path(whole))
    np.testing.assert_allclose(np.stack([path[:, :h].sum(1) for h in HORIZONS], 1), whole, rtol=1e-5)
    against_itself = np.exp(daily_path(np.array([[4.0, 3.0, 21.0]])))  # less over a week than over its first day
    np.testing.assert_allclose(against_itself[0, 1:5], 0.1 * 3.0 / 5, rtol=1e-5)


@pytest.mark.gpu
def test_a_run_on_the_card_says_its_name_and_its_memory() -> None:
    used = torch.zeros(2**20, device="cuda")
    machine = provenance.hardware(Runtime(device="cuda"))
    assert machine.gpu == torch.cuda.get_device_name()
    assert machine.driver
    assert machine.peak_gpu_mib is not None
    assert machine.peak_gpu_mib >= used.nbytes / 2**20
