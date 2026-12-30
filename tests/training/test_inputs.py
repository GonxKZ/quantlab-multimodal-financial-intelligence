"""What a network is given to read: only what was known, with the scale of the members of its fit window."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from quantlab.contracts.models import FitWindow, Strict
from quantlab.contracts.panel import HORIZONS, Compact, Panel
from quantlab.errors import ConfigError
from quantlab.training import inputs
from quantlab.training._tensors import tensor
from quantlab.training.interfaces import OWN, NeuralParams

CPU = torch.device("cpu")
WINDOW = FitWindow(0, 400)


class Nothing(Strict):
    pass


def asking(**settings: object) -> NeuralParams[Nothing]:
    return NeuralParams[Nothing].model_validate(settings)


def with_features(panel: Panel, **features: Compact) -> Panel:
    return inputs.with_own(replace(panel, features={f"made.{name}": values for name, values in features.items()}))


def noise(panel: Panel, seed: int = 0) -> Compact:
    return np.random.default_rng(seed).normal(3, 2, panel.variance.shape).astype(np.float32)


def test_a_scale_is_the_one_of_the_members_that_were_observed(small_panel: Panel) -> None:
    """Neither the filler of a gap nor a company that is not in the universe yet moves it."""
    values = noise(small_panel)
    values[::3] = np.nan
    panel = with_features(small_panel, x=values)
    outside = ~panel.members
    assert outside[:401].any()
    scale = inputs.Reading.of(panel, WINDOW, asking(channels=["made."])).scales["made.x"]
    seen = values[:401][panel.members[:401] & np.isfinite(values[:401])]
    assert (scale.mean, scale.deviation) == (pytest.approx(seen.mean(), rel=1e-6), pytest.approx(seen.std(), rel=1e-5))
    moved = with_features(small_panel, x=np.where(outside, 1e6, values).astype(np.float32))
    assert inputs.Reading.of(moved, WINDOW, asking(channels=["made."])).scales["made.x"] == scale


def test_a_gap_reads_as_an_average_day_and_a_value_out_of_range_as_the_last_one_seen(small_panel: Panel) -> None:
    values = noise(small_panel)
    values[10, 0], values[450, 1] = np.nan, 1e6
    panel = with_features(small_panel, x=values, constant=np.ones_like(values), later=np.full_like(values, np.nan))
    panel.features["made.constant"][420:] = 7.0
    panel.features["made.later"][420:] = 5.0
    reading = inputs.Reading.of(panel, WINDOW, asking(slow={"made": ["made."]}))
    loaded = reading.load(panel, inputs.corrected(panel, "ewma"), 21, CPU).slow["made"].numpy()
    x, constant, later = (reading.slow["made"].index(f"made.{name}") for name in ("x", "constant", "later"))
    assert loaded[10, 0, x] == 0
    assert loaded[450, 1, x] == pytest.approx(reading.scales["made.x"].high, rel=1e-6)
    assert not loaded[..., [constant, later]].any()  # nobody learned what to do with them


def test_a_batch_is_what_was_known_at_each_origin(small_panel: Panel) -> None:
    panel = with_features(small_panel, x=noise(small_panel))
    reading = inputs.Reading.of(panel, WINDOW, asking(channels=["made."], slow={"made": ["made."]}))
    loaded = reading.load(panel, inputs.corrected(panel, "ewma"), 21, CPU)
    everyone = np.ones_like(panel.members)
    rows, columns = np.array([30, 200]), np.array([[1], [3]])
    batch = loaded.batch(inputs.Places.at(rows, columns, everyone, everyone, CPU), sections=False)
    assert reading.channels == (*OWN, "made.x")
    assert batch.history.shape == (2, 21, 4)
    torch.testing.assert_close(batch.history[1], loaded.history[180:201, 3])
    torch.testing.assert_close(batch.slow["made"][0], loaded.slow["made"][30, 1])
    level = tensor(panel.features["level"][[30, 200], [1, 3]], CPU)
    torch.testing.assert_close(batch.offset, level[:, None].expand(-1, 21))


def test_a_name_that_is_not_in_the_panel_is_an_error(small_panel: Panel) -> None:
    panel = with_features(small_panel, x=noise(small_panel))
    for wrong in ({"channels": ["nothing."]}, {"slow": {"macro": ["made.", "nothing."]}}):
        with pytest.raises(ConfigError, match=r"starts with nothing\."):
            inputs.Reading.of(panel, WINDOW, asking(**wrong))
    reading = inputs.Reading.of(panel, WINDOW, asking(channels=["made."]))
    with pytest.raises(ConfigError, match=r"fitted with 'made\.x'"):
        reading.load(inputs.with_own(small_panel), panel.features["level"][..., None], 21, CPU)
    with pytest.raises(ConfigError, match="corrects 'base'"):
        inputs.corrected(panel, "base")


def test_the_timetable_is_the_one_that_was_announced() -> None:
    """The eve of Thanksgiving: a half session, a weekend and the end of the year. And the eve of a hurricane."""
    marks = inputs.timetable(np.array(["2015-11-25", "2012-10-26"], "datetime64[D]"))
    assert marks.shape == (2, 21, 7)
    assert (marks[..., :5].sum(-1) == 1).all()
    weekday = marks[..., :5].argmax(-1)
    assert weekday[0, :6].tolist() == [4, 0, 1, 2, 3, 4]
    assert np.flatnonzero(marks[0, :, 5]).tolist() == [0, 19]  # that Friday and the eve of Christmas
    assert np.flatnonzero(marks[0, :, 6]).tolist() == []
    assert weekday[1, :3].tolist() == [0, 1, 2]  # nobody expected that the exchange would close on two of them
    december = inputs.timetable(np.array(["2015-12-28"], "datetime64[D]"))[0]
    assert np.flatnonzero(december[:, 6]).tolist() == [2]


def test_the_last_tenth_judges_and_does_not_share_an_outcome_with_the_rest() -> None:
    known = np.zeros((300, 4), np.bool_)
    known[50:250] = True
    taught, judged = inputs.hold_out(known)
    learned, held = np.flatnonzero(taught.any(1)), np.flatnonzero(judged.any(1))
    assert (learned[0], held[0], held[-1], len(held)) == (50, 230, 249, 20)
    assert learned[-1] + max(HORIZONS) == held[0]


def test_a_section_has_everybody_who_was_there_and_nobody_twice() -> None:
    there = np.array([[1, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]], np.bool_)
    rows, columns = inputs.arrange(there, sections=True)
    assert rows.tolist() == [0, 2]
    assert columns[0].tolist() == [0, 2, 3]
    assert columns[1, 0] == 1
    assert len(set(columns[1].tolist())) == 3
    assert there[rows[:, None], columns].sum() == there.sum()
    alone = inputs.arrange(there, sections=False)
    assert list(zip(alone[0].tolist(), alone[1][:, 0].tolist(), strict=True)) == [(0, 0), (0, 2), (0, 3), (2, 1)]


def test_the_path_of_a_forecast_adds_up_to_it() -> None:
    whole = np.array([[1.0, 5.0, 21.0], [3.0, 7.0, 20.0]])
    path = np.exp(inputs.daily_path(whole))
    np.testing.assert_allclose(np.stack([path[:, :h].sum(1) for h in HORIZONS], 1), whole, rtol=1e-5)
    against_itself = np.exp(inputs.daily_path(np.array([[4.0, 3.0, 21.0]])))  # less over a week than over its first day
    np.testing.assert_allclose(against_itself[0, 1:5], 0.1 * 3.0 / 5, rtol=1e-5)
