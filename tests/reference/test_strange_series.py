"""What happens to a model when one of its assets has a strange series, and to the assets next to it."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quantlab import models
from quantlab.contracts.forecasts import FIELDS, Forecast
from quantlab.contracts.models import Component, FitWindow, Runtime
from quantlab.contracts.panel import HORIZONS, Matrix, Panel

type Build = Callable[..., Panel]

LAST = 999
VARIANCE = {
    "last_value": Component(name="reference.last_value"),
    "har": Component(name="reference.har"),
    "log_har": Component(name="reference.log_har"),
    "log_har by qlike": Component(name="reference.log_har", params={"loss": "qlike"}),
    "log_har with falls": Component(name="reference.log_har", params={"falls": True}),
    "log_har iterated": Component(name="reference.log_har", params={"iterated": True, "loss": "qlike", "falls": True}),
    "garch": Component(name="reference.garch"),
    "gjr": Component(name="reference.garch", params={"tilted": True}),
    "markov_har": Component(name="regime.markov_har"),
}
ALONE = {**VARIANCE, "mean": Component(name="reference.mean"), "arima": Component(name="reference.arima")}
MARKET = {
    "log_har with market": Component(name="reference.log_har", params={"market": True}),
    "log_har with everything": Component(
        name="reference.log_har", params={"market": True, "falls": True, "iterated": True}
    ),
}


def said(model: Component, panel: Panel, origins: tuple[int, ...] = (LAST, 1010, 1020)) -> Forecast:
    fitted = models.get(model.name).build(model.params, Runtime())
    fitted.fit(panel.until(LAST), FitWindow(0, LAST), HORIZONS, seed=0)
    return fitted.predict(panel, np.asarray(origins))


def columns(forecast: Forecast, chosen: list[int]) -> dict[str, Any]:
    given = {name: getattr(forecast, name) for name in FIELDS}
    return {name: values[:, chosen] for name, values in given.items() if values is not None}


def changed(panel: Panel, column: int, variance: Matrix, returns: Matrix) -> Panel:
    """The same panel with another series in one column."""
    arrays = {"variance": variance, "returns": returns}
    there = np.isfinite(variance)
    whole = {name: getattr(panel, name).copy() for name in ("variance", "returns", "rank")}
    for name, values in arrays.items():
        whole[name][:, column] = values
    whole["rank"][:, column] = np.where(there, column + 1, 0)
    return replace(panel, **whole)


@pytest.mark.parametrize("name", ALONE)
def test_an_asset_gets_the_same_forecast_alone_or_in_company(prices: Panel, name: str) -> None:
    whole = said(ALONE[name], prices)
    for column in (0, 4):
        alone = replace(
            prices,
            assets=prices.assets[column : column + 1],
            symbols=prices.symbols[column : column + 1],
            kinds=prices.kinds[column : column + 1],
            **{
                field: getattr(prices, field)[:, column : column + 1]
                for field in ("rank", "variance", "returns", "overnight", "dollar_volume", "quality")
            },
        )
        ours = columns(said(ALONE[name], alone), [0])
        for field, values in columns(whole, [column]).items():
            np.testing.assert_allclose(ours[field], values, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("name", [*ALONE, *MARKET])
@pytest.mark.parametrize("strange", ["constant", "still", "gaps", "short", "gone", "empty", "zeros"])
def test_a_strange_series_leaves_the_others_alone(prices: Panel, name: str, strange: str) -> None:
    """It gets no forecast, or a possible one, and nobody else notices: not even an average of the whole market."""
    model, rows = {**ALONE, **MARKET}[name], len(prices.sessions)
    variance, returns = prices.variance[:, 2].copy(), prices.returns[:, 2].copy()
    match strange:
        case "constant":
            variance[:], returns[:] = 1e-4, 0.01
        case "still":
            variance[:], returns[:] = 0, 0
        case "gaps":
            variance[::3], returns[::3] = np.nan, np.nan
        case "short":
            variance[: LAST - 498], returns[: LAST - 498] = np.nan, np.nan  # 499 sessions
        case "gone":
            variance[700:], returns[700:] = np.nan, np.nan
        case "empty":
            variance[:], returns[:] = np.nan, np.nan
        case _:
            still = np.arange(rows) % 4 > 0
            variance[still], returns[still] = 0, 0
    other = changed(prices, 2, variance, returns)
    there = said(model, other)
    others = [0, 1, 3, 4, 5]
    if name in MARKET:  # the average of the market has one more voice: it moves a little, and stays a number
        assert all(np.isfinite(values).all() for values in columns(there, others).values())
    else:
        before = columns(said(model, prices), others)
        for field, values in columns(there, others).items():
            np.testing.assert_allclose(values, before[field], rtol=1e-6, atol=1e-12)
    for field, values in columns(there, [2]).items():
        spoken = values[np.isfinite(values)]
        assert field == "mean" or (spoken > 0).all()
        assert (np.abs(spoken) < 1).all() or field == "degrees"


@pytest.mark.parametrize("name", [*VARIANCE, *MARKET])
def test_a_constant_variance_is_repeated(panel_of: Build, prices: Panel, name: str) -> None:
    """The returns go up and down by the same amount: every model has to say what it has always seen."""
    sign = np.where(np.random.default_rng(1).random(len(prices.sessions)) < 0.5, -1.0, 1.0)
    panel = changed(prices, 2, np.full(len(sign), 1e-4), 0.01 * sign)
    given = columns(said({**VARIANCE, **MARKET}[name], panel), [2])["variance"][:, 0]
    np.testing.assert_allclose(given, np.broadcast_to(1e-4 * np.asarray(HORIZONS), given.shape), rtol=0.02)


@pytest.mark.parametrize("name", [*ALONE, *MARKET])
def test_an_asset_is_found_by_its_name_and_not_by_its_place(prices: Panel, name: str, tmp_path: Path) -> None:
    """A panel of another day has other columns. A company that the model never saw gets nothing."""
    model = {**ALONE, **MARKET}[name]
    spec = models.get(model.name)
    fitted = spec.build(model.params, Runtime())
    fitted.fit(prices.until(LAST), FitWindow(0, LAST), HORIZONS, seed=0)
    fitted.save(tmp_path)
    turned = [5, 3, 1, 0, 2, 4]
    names = tuple("new" if column == 3 else prices.assets[column] for column in turned)
    shuffled = replace(
        prices,
        assets=names,
        symbols=names,
        **{
            field: getattr(prices, field)[:, turned]
            for field in ("rank", "variance", "returns", "overnight", "dollar_volume", "quality")
        },
    )
    origins = np.array([LAST, 1005])
    whole = fitted.predict(prices, origins)
    other = spec.read(tmp_path, Runtime()).predict(shuffled, origins)
    known = [0, 2, 3, 4, 5]
    if name not in MARKET:  # without its floor, the stranger is one voice less in the average
        before = columns(whole, [turned[place] for place in known])
        for field, values in columns(other, known).items():
            np.testing.assert_allclose(values, before[field], rtol=1e-6, atol=1e-12)
    if name != "last_value":  # it estimates nothing, so nobody is a stranger
        for values in columns(other, [1]).values():
            assert np.isnan(values).all()
