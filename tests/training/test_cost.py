"""The tool that measures the networks, on a small market and without a card."""

import json
from pathlib import Path

import pytest

from quantlab.contracts.models import Runtime
from quantlab.contracts.panel import Panel
from quantlab.training import cost

SMALL = {"context": 21, "batch": 64, "epoch_windows": 256, "epochs": 2}


@pytest.fixture(scope="module")
def tiny() -> Panel:
    return cost.invented(300, 12, 5)


def test_the_members_of_the_invented_market_change_and_are_always_as_many(tiny: Panel) -> None:
    assert tiny.variance.shape == (300, 12)
    assert (tiny.members.sum(1) == 5).all()
    assert tiny.members.any(0).all()


def test_a_measurement_says_what_a_step_costs_and_how_busy_the_machine_was(tiny: Panel) -> None:
    found = cost.measure(["neural.linear", "neural.tft"], tiny, Runtime(), SMALL, turns=1)
    assert found.keys() == {"linear 64", "tft 64", "machine"}
    for name in ("linear 64", "tft 64"):
        assert 0 < found[name]["fastest"] == found[name]["median"]
        assert len(found[name]["first"]) == 1
    assert found["tft 64"]["parameters"] > found["linear 64"]["parameters"] == 21 * (21 * 3 + 1)
    assert [state.keys() for state in found["machine"]] == [{"load", "mhz"}] * 2


def test_two_fits_with_the_same_seed_do_not_differ_on_the_processor(tiny: Panel) -> None:
    found = cost.twice("neural.gru", tiny, Runtime(), SMALL)
    assert (found["log_variance_max"], found["weight_max"]) == (0, 0)


def test_the_file_says_how_it_was_made(tiny: Panel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cost, "invented", lambda: tiny)
    monkeypatch.setattr(cost.torch.cuda, "is_available", lambda: False)
    asked = [str(tmp_path / "new" / "cost.json"), "neural.linear", "--turns", "1"]
    cost.main(asked)
    found = json.loads((tmp_path / "new" / "cost.json").read_text())
    assert found["linear 2048"]["fastest"] > 0
    assert found["made"].keys() >= {"command", "commit", "clean", "at", "seconds", "hardware"}
    assert found["made"]["command"].startswith("python -m quantlab.training.cost ")
