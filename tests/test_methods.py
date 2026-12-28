"""The average of a method: each part is corrected with all its history, and then only the shared origins count."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from quantlab import postprocess
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Component
from quantlab.contracts.panel import Panel
from quantlab.contracts.runs import Method
from quantlab.methods import average, combine

STEP = '''
"""Multiply each forecast by how many the method had already given, itself included."""

from dataclasses import replace

import numpy as np

from quantlab.contracts.components import Step, StepSpec
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Strict
from quantlab.contracts.panel import Panel


def create(params: Strict) -> Step:
    def step(forecast: Forecast, panel: Panel) -> Forecast:
        given = np.arange(1, len(forecast.origins) + 1, dtype=np.float32)
        return replace(forecast, variance=forecast.variance * given[:, None, None])

    return step


SPEC = StepSpec(params=Strict, create=create)
'''


@pytest.fixture
def counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Component:
    (tmp_path / "counted.py").write_text(STEP)
    monkeypatch.setattr(postprocess, "__path__", [*postprocess.__path__, str(tmp_path)])
    return Component(name="counted")


def said(first: int, last: int, variance: float) -> Forecast:
    origins = np.arange(first, last + 1)
    return Forecast(
        origins=origins,
        horizons=(1, 5),
        cleanliness=np.full(len(origins), "A"),
        variance=np.full((len(origins), 3, 2), variance, np.float32),
    )


def test_who_starts_later_leaves_the_others_their_history(small_panel: Panel, counted: Component) -> None:
    given = {"long": [said(100, 199, 1.0)], "late": [said(150, 219, 3.0)]}
    method = Method(id="both", parts=("long", "late"), part_steps=(counted,), steps=(counted,))
    both = combine(method, small_panel, given.__getitem__)
    assert both.origins.tolist() == list(range(150, 200))
    assert both.variance is not None
    assert both.variance[0] == pytest.approx((51 * 1.0 + 1 * 3.0) / 2)  # the 51st of one and the first of the other
    assert both.variance[-1] == pytest.approx((100 * 1.0 + 50 * 3.0) / 2 * 50)


def test_an_average_is_as_clean_as_its_worst_part_and_keeps_the_weight_of_the_tails() -> None:
    normal, heavy = (
        replace(said(0, 1, variance), cleanliness=np.array(clean), degrees=np.full((2, 3, 2), degrees, np.float32))
        for variance, clean, degrees in ((1.0, ["A", "C"], np.inf), (3.0, ["B1", "A"], 5.0))
    )
    both = average([normal, heavy])
    assert both.cleanliness.tolist() == ["B1", "C"]
    assert both.variance is not None
    assert both.degrees is not None
    np.testing.assert_allclose(both.variance, 2.0)
    np.testing.assert_allclose(both.degrees, 10.0)  # half of the inverse of five


def test_parts_that_never_speak_on_the_same_day_are_an_error(small_panel: Panel) -> None:
    given = {"early": [said(100, 149, 1.0)], "late": [said(150, 199, 3.0)]}
    with pytest.raises(ValueError, match=r"both: early, late have no origin in common"):
        combine(Method(id="both", parts=("early", "late")), small_panel, given.__getitem__)
