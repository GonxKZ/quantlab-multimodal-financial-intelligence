"""What the loop does with the machine that it is given."""

import pytest
import torch

from quantlab import models, provenance
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Panel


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


@pytest.mark.gpu
def test_a_run_on_the_card_says_its_name_and_its_memory() -> None:
    used = torch.zeros(2**20, device="cuda")
    machine = provenance.hardware(Runtime(device="cuda"))
    assert machine.gpu == torch.cuda.get_device_name()
    assert machine.driver
    assert machine.peak_gpu_mib is not None
    assert machine.peak_gpu_mib >= used.nbytes / 2**20
