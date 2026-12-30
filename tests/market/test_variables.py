"""Every variable against its formula worked out one day and one asset at a time, on a short series with gaps."""

import math
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from numpy.typing import NDArray

from quantlab import discovery, sessions
from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.panel import AssetKind, Compact, Matrix, Panel
from quantlab.contracts.tables import MemoryTables

LONG = 252
DAYS = (0, 40, 201, 251, 270, 299)  # too soon for some windows, just enough for others, and with everything
FUND, GAPS, STILL, YOUNG = 0, 2, 3, 4

type Series = NDArray[np.float64]
type Formula = Callable[[Panel, int, int], float]


@pytest.fixture(scope="module")
def short() -> Panel:
    """300 sessions of a fund and four companies: one with gaps, one that hardly moves and one that starts late."""
    rng = np.random.default_rng(0)
    days, closes = sessions.between(date(2015, 1, 2), date(2016, 3, 11))
    shape = (len(days), 5)
    assert shape[0] == 300
    size = 0.01 * np.exp(rng.normal(0, 0.4, shape))
    returns = size * rng.standard_normal(shape)
    returns[:, 1:3] += 0.7 * returns[:, [FUND]]
    variance = returns**2 * rng.uniform(0.5, 2.0, shape) + 1e-6
    traded = np.exp(rng.normal(16, 0.5, shape))
    absent = np.zeros(shape, np.bool_)
    absent[:, GAPS] = rng.random(shape[0]) < 0.12
    absent[:95, YOUNG] = True
    returns[270:, STILL], variance[260:, STILL], traded[299, STILL] = 0.0, 0.0, 0.0
    for values in (returns, variance, traded):
        values[absent] = np.nan
    rank = np.ones(shape, np.int16)
    rank[:, FUND] = 0
    rank[:280, YOUNG] = 0  # it trades long before it is in the universe
    names = ("fund", "a", "gaps", "still", "young")
    return Panel(
        sessions=days,
        closes=closes,
        assets=names,
        symbols=names,
        kinds=(AssetKind.ETF, *[AssetKind.STOCK] * 4),
        market=FUND,
        rank=rank,
        variance=variance,
        returns=returns,
        overnight=np.zeros(shape),
        dollar_volume=traded,
        quality=np.zeros(shape, np.uint16),
        features={},
        documents={},
        version="short",
    )


def computed(name: str, panel: Panel) -> dict[str, Compact]:
    spec = discovery.load("quantlab.features", f"market.{name}", FeatureSpec)
    return dict(spec.compute(panel, MemoryTables({}, "none")))


def mean(values: Series, t: int, length: int) -> float:
    """Of the last `length` days, today included, if four out of five have a value."""
    if t + 1 < length:
        return math.nan
    seen = [float(value) for value in values[t + 1 - length : t + 1] if math.isfinite(value)]
    return sum(seen) / len(seen) if len(seen) >= 0.8 * length else math.nan


def usual(values: Series, t: int) -> float:
    """The long average of the asset, and nothing where it is zero."""
    return mean(values, t, LONG) or math.nan


def log_ratio(short_one: float, long_one: float) -> float:
    ratio = short_one / long_one
    return math.nan if math.isnan(ratio) else math.log(max(ratio, 1e-3))


def standard(panel: Panel, t: int, n: int, length: int) -> float:
    """Return of the last days, in deviations of the asset."""
    return mean(panel.returns[:, n], t, length) * math.sqrt(length) / math.sqrt(usual(panel.variance[:, n], t))


def relative(panel: Panel, t: int, n: int, length: int) -> float:
    return log_ratio(mean(panel.variance[:, n], t, length), usual(panel.variance[:, n], t))


def falls(panel: Panel, t: int, n: int, length: int) -> float:
    returns, variance = panel.returns[:, n], panel.variance[:, n]
    fell = np.asarray([v if r < 0 else r * v * 0 for r, v in zip(returns, variance, strict=True)])
    return math.log1p(mean(fell, t, length) / usual(variance, t))


def long_level(panel: Panel, t: int, n: int) -> float:
    return math.log(usual(panel.variance[:, n], t))


def momentum(panel: Panel, t: int, n: int, length: int) -> float:
    returns = panel.returns[:, n]
    size = math.sqrt(mean(returns**2, t, length))
    return mean(returns, t, length) * math.sqrt(length) / size if size else math.nan


def below_the_top(panel: Panel, t: int, n: int, length: int) -> float:
    returns = np.nan_to_num(panel.returns[:, n])
    path = [float(returns[: s + 1].sum()) for s in range(t + 1)]
    return (path[t] - max(path[-length:])) / math.sqrt(length * usual(panel.variance[:, n], t))


def first_lag(panel: Panel, t: int, n: int, length: int) -> float:
    returns = panel.returns[:, n]
    pairs = np.asarray([math.nan, *(float(returns[s] * returns[s - 1]) for s in range(1, t + 1))])
    square = mean(returns**2, t, length)
    return mean(pairs, t, length) / square if square else math.nan


def week_ratio(panel: Panel, t: int, n: int, length: int) -> float:
    returns = panel.returns[:, n]
    weeks = np.asarray([(5 * mean(returns, s, 5)) ** 2 for s in range(t + 1)])
    square = mean(returns**2, t, length)
    return mean(weeks, t, length) / (5 * square) if square else math.nan


def traded(panel: Panel, n: int) -> Series:
    return np.asarray([value if value > 0 else math.nan for value in panel.dollar_volume[:, n]])


def volume(panel: Panel, t: int, n: int, length: int) -> float:
    return log_ratio(mean(traded(panel, n), t, length), usual(traded(panel, n), t))


def illiquidity(panel: Panel, t: int, n: int, length: int) -> float:
    per_dollar = np.abs(panel.returns[:, n]) / traded(panel, n)
    return log_ratio(mean(per_dollar, t, length), usual(per_dollar, t))


def beta(panel: Panel, t: int, n: int, length: int) -> float:
    own, market = panel.returns[:, n], panel.returns[:, FUND]
    return mean(own * market, t, length) / mean(np.where(np.isfinite(own), market, np.nan) ** 2, t, length)


def correlation(panel: Panel, t: int, n: int, length: int) -> float:
    own, market = panel.returns[:, n], panel.returns[:, FUND]
    both = mean(own**2, t, length) * mean(np.where(np.isfinite(own), market, np.nan) ** 2, t, length)
    return mean(own * market, t, length) / math.sqrt(both) if both else math.nan


def of_the_universe(what: Callable[[Panel, int, int, int], float], length: int, moment: str) -> Formula:
    """Mean or deviation over the assets that were in the universe that day."""

    def formula(panel: Panel, t: int, n: int) -> float:
        inside = [c for c in range(len(panel.assets)) if panel.members[t, c]]
        values = [value for c in inside if math.isfinite(value := what(panel, t, c, length))]
        if not values:
            return math.nan
        average = sum(values) / len(values)
        if moment == "mean":
            return average
        return math.sqrt(sum((value - average) ** 2 for value in values) / len(values))

    return formula


def at(what: Callable[[Panel, int, int, int], float], length: int) -> Formula:
    return lambda panel, t, n: what(panel, t, n, length)


def ahead(panel: Panel, t: int, steps: int) -> list[date]:
    """The next sessions, and nobody expected any other: there is no sudden closure in 2015 or 2016."""
    today: date = panel.sessions[t].item()
    days, _ = sessions.between(today + timedelta(days=1), today + timedelta(days=60))
    return [day.item() for day in days[:steps]]


def wait(panel: Panel, t: int, n: int, length: int) -> float:
    return float((ahead(panel, t, length)[-1] - panel.sessions[t].item()).days)


def half(panel: Panel, t: int, n: int, length: int) -> float:
    short_days = {date(2015, 11, 27), date(2015, 12, 24)}
    return float(len(short_days & set(ahead(panel, t, length))))


def weekday(panel: Panel, t: int, n: int) -> float:
    return float(ahead(panel, t, 1)[0].weekday())


def quarter_day(panel: Panel, t: int, n: int) -> float:
    day = ahead(panel, t, 1)[0]
    return float((day - date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)).days)


FORMULAS: dict[str, dict[str, Formula]] = {
    "returns": {str(k): at(standard, k) for k in (1, 5, 21)},
    "volatility": {str(k): at(relative, k) for k in (1, 2, 5, 10, 22, 66)}
    | {f"falls_{k}": at(falls, k) for k in (1, 5, 22)}
    | {"long": long_level},
    "momentum": {str(k): at(momentum, k) for k in (21, 63, 252)},
    "drawdown": {str(k): at(below_the_top, k) for k in (63, 252)},
    "autocorrelation": {f"lag_{k}": at(first_lag, k) for k in (63, 252)}
    | {f"week_{k}": at(week_ratio, k) for k in (63, 252)},
    "liquidity": {f"volume_{k}": at(volume, k) for k in (1, 5, 22)}
    | {f"illiquidity_{k}": at(illiquidity, k) for k in (5, 22)},
    "correlation": {f"beta_{k}": at(beta, k) for k in (63, 252)} | {str(k): at(correlation, k) for k in (63, 252)},
    "cross_section": {
        f"{label}_{moment}_{k}": of_the_universe(what, k, moment)
        for label, what, lengths in (("variance", relative, (1, 5, 22)), ("return", standard, (1, 5)))
        for moment in ("mean", "spread")
        for k in lengths
    },
    "calendar": {"weekday": weekday, "quarter_day": quarter_day}
    | {f"wait_{k}": at(wait, k) for k in (1, 5, 21)}
    | {f"half_{k}": at(half, k) for k in (1, 5, 21)},
}


def test_every_variable_has_a_formula() -> None:
    found = {name.removeprefix("market.") for name in discovery.names("quantlab.features") if name[:7] == "market."}
    assert found == FORMULAS.keys(), "a module of the market without its formula worked out by hand"


@pytest.mark.parametrize("name", FORMULAS)
def test_a_variable_is_what_its_formula_says(short: Panel, name: str) -> None:
    given = computed(name, short)
    assert given.keys() == FORMULAS[name].keys()
    for label, formula in FORMULAS[name].items():
        assert given[label].dtype == np.float32
        by_hand = np.asarray([[formula(short, t, n) for n in range(5)] for t in DAYS])
        np.testing.assert_allclose(given[label][list(DAYS)], by_hand, rtol=2e-5, atol=2e-6, err_msg=f"{name}.{label}")
        assert np.isfinite(by_hand[-1]).any(), f"{name}.{label} is never seen"


@pytest.mark.parametrize("name", FORMULAS)
def test_no_variable_is_infinite(short: Panel, name: str) -> None:
    """One company stops moving, and another day it trades nothing: a forest refuses a table with an infinity."""
    for label, values in computed(name, short).items():
        assert not np.isinf(values).any(), f"{name}.{label}"


def test_the_size_of_an_asset_does_not_matter(short: Panel) -> None:
    """Twice the moves and a thousand times the money: only the long level and what depends on the fund notice."""
    louder = replace(
        short, returns=short.returns * 2, variance=short.variance * 4, dollar_volume=short.dollar_volume * 1000
    )
    for name in FORMULAS:
        for label, values in computed(name, louder).items():
            change = np.log(4) if (name, label) == ("volatility", "long") else 0
            np.testing.assert_allclose(values, computed(name, short)[label] + change, rtol=1e-4, atol=1e-5)


def test_an_average_of_the_market_ignores_who_is_not_in_it(short: Panel) -> None:
    """The young company moves ten times more on the last day: that only counts if it is in the universe."""
    day = len(short.sessions) - 1
    louder: Matrix = short.returns.copy()
    louder[day, YOUNG] *= 10
    for place in (0, 1):
        rank = short.rank.copy()
        rank[day, YOUNG] = place
        calm = computed("cross_section", replace(short, rank=rank))["return_mean_1"][day, FUND]
        agitated = computed("cross_section", replace(short, rank=rank, returns=louder))["return_mean_1"][day, FUND]
        assert np.isfinite(calm)
        assert (agitated != calm) == (place > 0)


def test_a_sudden_closure_is_not_in_the_calendar() -> None:
    """At the close of the Friday before Sandy, everybody expected to trade on Monday."""
    days, closes = sessions.between(date(2012, 10, 1), date(2012, 11, 30))
    empty = np.full((len(days), 1), np.nan)
    panel = Panel(
        sessions=days, closes=closes, assets=("a",), symbols=("a",), kinds=(AssetKind.ETF,), market=0,
        rank=np.zeros((len(days), 1), np.int16), variance=empty, returns=empty, overnight=empty, dollar_volume=empty,
        quality=np.zeros((len(days), 1), np.uint16), features={}, documents={}, version="sandy",
    )  # fmt: skip
    friday = days.tolist().index(date(2012, 10, 26))
    given = computed("calendar", panel)
    assert days[friday + 1].item() == date(2012, 10, 31)
    assert [given[label][friday, 0] for label in ("weekday", "wait_1", "wait_5")] == [0, 3, 7]
