"""What the battery asks of every model, for each library and each output. The battery only sees the variance."""

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from quantlab import models
from quantlab.contracts.forecasts import FIELDS, LEVELS, Forecast
from quantlab.contracts.models import FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Panel
from quantlab.errors import ConfigError
from quantlab.models.trees import quantile_forest, random_forest

SMALL: dict[str, dict[str, Any]] = {
    "random_forest": {"trees": 20, "rows_per_tree": 1000},
    "quantile_forest": {"trees": 20, "rows_per_tree": 1000},
    "xgboost": {"trees": 20, "leaves": 8, "least_rows": 40},
    "lightgbm": {"trees": 20, "leaves": 8, "least_rows": 40},
    "catboost": {"trees": 20, "depth": 3},
}
GIVES = {"variance": {"variance"}, "return": {"mean"}, "quantiles": {"quantiles", "shortfall"}}
CASES = [(name, target) for name in SMALL for target in GIVES if (name, target) != ("random_forest", "quantiles")]
LAST, ORIGINS = 499, np.arange(500, 520)


def fitted(name: str, target: str, panel: Panel, last: int = LAST, seed: int = 0, threads: int = 1) -> Any:
    model = models.get(f"trees.{name}").build({"target": target, "every": 1, **SMALL[name]}, Runtime(threads=threads))
    model.fit(panel.until(last), FitWindow(0, last), HORIZONS, seed)
    return model


def given(forecast: Forecast) -> dict[str, np.ndarray[Any, Any]]:
    values = {name: getattr(forecast, name) for name in FIELDS}
    return {name: value for name, value in values.items() if value is not None}


def same(one: Forecast, two: Forecast) -> bool:
    mine, other = given(one), given(two)
    return mine.keys() == other.keys() and all(np.array_equal(mine[k], other[k], equal_nan=True) for k in mine)


@pytest.mark.parametrize(("name", "target"), CASES)
def test_the_same_seed_gives_the_same_numbers_also_from_a_file(
    panel: Panel, name: str, target: str, tmp_path: Path
) -> None:
    model, seen = fitted(name, target, panel), panel.until(int(ORIGINS[-1]))
    said = model.predict(seen, ORIGINS)
    assert given(said).keys() == GIVES[target]
    assert same(said, fitted(name, target, panel).predict(seen, ORIGINS))
    assert not same(said, fitted(name, target, panel, seed=1).predict(seen, ORIGINS))  # or three seeds would be one
    model.save(tmp_path)
    stored = models.get(f"trees.{name}").read(tmp_path, Runtime())
    assert same(said, stored.predict(seen, ORIGINS))
    assert {file.suffix for file in tmp_path.iterdir()} <= {".json", ".skops", ".ubj", ".txt", ".cbm"}


@pytest.mark.parametrize(("name", "target"), CASES)
def test_it_speaks_of_who_has_a_price_and_a_year_behind(panel: Panel, name: str, target: str) -> None:
    said = fitted(name, target, panel).predict(panel.until(600), np.arange(500, 601))
    known = np.isfinite(panel.variance[500:601])
    new = [panel.assets.index("S003")]  # it starts to trade in the middle of the block
    assert known[:, new].any()
    known[:, new] = False
    for values in given(said).values():
        assert (np.isfinite(values) == known.reshape(*known.shape, *[1] * (values.ndim - 2))).all()
    if target == "variance":
        assert (given(said)["variance"][known] > 0).all()


@pytest.mark.parametrize("name", [name for name, target in CASES if target == "quantiles"])
def test_quantiles_do_not_cross_and_the_shortfall_is_below_its_own(panel: Panel, name: str) -> None:
    said = fitted(name, "quantiles", panel).predict(panel.until(int(ORIGINS[-1])), ORIGINS)
    assert said.quantiles is not None
    assert said.shortfall is not None
    use = np.isfinite(said.quantiles[..., 0])
    assert (np.diff(said.quantiles[use], axis=-1) >= 0).all()
    assert (said.shortfall[use] <= said.quantiles[use][:, : len(LEVELS[:2])]).all()
    assert (said.quantiles[use][:, 0] < 0).all()


@pytest.mark.parametrize(("name", "target"), CASES)
def test_a_company_that_has_not_entered_changes_no_forecast(
    build: Callable[[date], Panel], panel: Panel, name: str, target: str
) -> None:
    """Without it, or with its column and its prices in the panel, the others get the same numbers."""
    last = 300
    without, whole = build(panel.sessions[last].item()), panel.until(last)
    assert set(without.assets) < set(whole.assets)
    others = [whole.assets.index(asset) for asset in without.assets]
    origins = np.arange(last - 5, last + 1)
    one, two = (given(fitted(name, target, seen, last).predict(seen, origins)) for seen in (without, whole))
    for field, values in one.items():
        np.testing.assert_array_equal(values, two[field][:, others])


def threads_of(name: str, model: Any) -> int:
    inner = model.models[1]
    if name == "xgboost":
        return int(json.loads(inner.save_config())["learner"]["generic_param"]["nthread"])
    if name == "lightgbm":
        return int(inner[0].params["num_threads"])
    return int(inner.get_param("thread_count"))


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "catboost"])
def test_the_threads_come_from_outside(panel: Panel, name: str) -> None:
    seen = panel.until(int(ORIGINS[-1]))
    alone, pair = fitted(name, "variance", panel), fitted(name, "variance", panel, threads=2)
    assert (threads_of(name, alone), threads_of(name, pair)) == (1, 2)
    one, two = alone.predict(seen, ORIGINS).variance, pair.predict(seen, ORIGINS).variance
    np.testing.assert_allclose(one, two, rtol=1e-4)
    assert same(pair.predict(seen, ORIGINS), fitted(name, "variance", panel, threads=2).predict(seen, ORIGINS))


@pytest.mark.parametrize(
    ("module", "kind"),
    [(random_forest, "RandomForestRegressor"), (quantile_forest, "RandomForestQuantileRegressor")],
)
def test_a_forest_grows_with_the_threads_that_it_is_given(
    panel: Panel, module: ModuleType, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """And they change nothing: each tree has its own seed, and the answers are added in order."""
    name, seen, before = module.__name__.rpartition(".")[2], panel.until(int(ORIGINS[-1])), getattr(module, kind)
    alone, used = fitted(name, "variance", panel), list[int]()

    def noted(**settings: Any) -> Any:
        used.append(settings["n_jobs"])
        return before(**settings)

    monkeypatch.setattr(module, kind, noted)
    pair = fitted(name, "variance", panel, threads=2)
    assert used == [2, 2, 2]
    assert same(pair.predict(seen, ORIGINS), alone.predict(seen, ORIGINS))


def test_it_fits_only_the_horizons_that_it_is_asked_for(panel: Panel) -> None:
    model = models.get("trees.lightgbm").build({"horizons": [1], "every": 1, **SMALL["lightgbm"]}, Runtime())
    report = model.fit(panel.until(LAST), FitWindow(0, LAST), HORIZONS, 0)
    said = model.predict(panel.until(520), np.arange(520, 521)).variance
    assert said is not None
    assert np.isfinite(said[..., 0]).any()
    assert np.isnan(said[..., 1:]).all()
    rows = report.details["rows"]
    assert isinstance(rows, dict)
    assert rows.keys() == {"1"}
    assert 0 < report.parameters <= 20 * 8


@pytest.mark.parametrize(
    ("settings", "change", "message"),
    [
        ({"horizons": [1, 3]}, {}, r"nobody asks for forecasts at \[3\] sessions"),
        ({}, {"features": {}}, "trees learn from variables"),
    ],
)
def test_an_order_without_sense_is_refused(
    panel: Panel, settings: dict[str, Any], change: dict[str, Any], message: str
) -> None:
    model = models.get("trees.lightgbm").build(settings, Runtime())
    with pytest.raises(ConfigError, match=message):
        model.fit(replace(panel, **change).until(LAST), FitWindow(0, LAST), HORIZONS, 0)


def test_a_panel_without_its_variables_is_refused(panel: Panel) -> None:
    model = fitted("lightgbm", "variance", panel)
    less = {name: values for name, values in panel.features.items() if name != "market.returns.1"}
    with pytest.raises(ConfigError, match=r"market\.returns\.1"):
        model.predict(replace(panel, features=less), ORIGINS)


def test_the_forest_of_means_sends_quantiles_to_the_other(panel: Panel) -> None:
    with pytest.raises(ValueError, match=r"trees\.quantile_forest"):
        fitted("random_forest", "quantiles", panel)
