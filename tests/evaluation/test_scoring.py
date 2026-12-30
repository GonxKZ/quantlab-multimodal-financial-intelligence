"""The scorer on the invented market: what a date weighs, who loses rows because of whom, and days not to be scored."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from scipy.special import ndtr, ndtri

from quantlab.contracts.forecasts import ALPHAS, LEVELS, Forecast
from quantlab.contracts.panel import AssetKind, Compact, Mask, Matrix, Panel, Rows, future_return, future_variance
from quantlab.errors import UserError
from quantlab.evaluation import losses, scoring
from quantlab.evaluation.scoring import ExposedError, Ground, Scores, score
from quantlab.features.regimes.simple import agitated
from quantlab.rolling import smooth

HORIZONS = (1, 5)
FIRST, LAST = 400, 700  # rows of the panel that are scored

type Say = Callable[..., Forecast]


@pytest.fixture(scope="module")
def panel(small_panel: Panel) -> Panel:
    """With one defective bar in the middle of the scored rows."""
    quality = np.zeros_like(small_panel.quality)
    quality[500, 3] = 4
    return replace(small_panel, quality=quality)


@pytest.fixture(scope="module")
def scored(panel: Panel) -> Mask:
    row = np.arange(len(panel.sessions))[:, None]
    return panel.members & (row >= FIRST) & (row < LAST)


@pytest.fixture(scope="module")
def ground(panel: Panel, scored: Mask) -> Ground:
    return Ground.of(panel, scored, HORIZONS, agitated(panel))


@pytest.fixture(scope="module")
def say(panel: Panel) -> Say:
    """A normal whose variance is the smoothed one times `scale`, and only the fields that are asked for."""
    daily = smooth(panel.variance, 0.94)
    tail = -np.exp(-(ndtri(ALPHAS) ** 2) / 2) / np.sqrt(2 * np.pi) / ALPHAS

    def build(*fields: str, scale: float = 1.0, origins: Rows | None = None) -> Forecast:
        rows = np.arange(380, 720) if origins is None else origins
        variance = scale * daily[rows][..., None] * np.asarray(HORIZONS)
        deviation = np.sqrt(variance)[..., None]
        whole: dict[str, Matrix] = {
            "variance": variance,
            "mean": np.zeros_like(variance) + 1e-4 * scale,
            "degrees": np.full_like(variance, np.inf),
            "quantiles": deviation * ndtri(LEVELS),
            "shortfall": deviation * tail,
        }
        given: dict[str, Compact] = {name: whole[name].astype(np.float32) for name in fields or whole}
        return Forecast(origins=rows, horizons=HORIZONS, cleanliness=np.full(len(rows), "A"), **given)

    return build


def scores_of(ground: Ground, methods: dict[str, Forecast]) -> Scores:
    said = {name: ground.hear(name, forecast) for name, forecast in methods.items()}
    return score(ground, said, next(iter(methods)))


def value(scores: Scores, method: str, metric: str, horizon: int = 1, group: str = "all") -> float:
    here = scores.tables["scores"].filter(method=method, metric=metric, horizon=horizon, group=group)
    assert len(here) == 1, f"{len(here)} values of {metric} at {horizon} for {method}, {group}"
    return here["value"].item()


def test_a_date_counts_once_however_many_assets_it_has(panel: Panel, scored: Mask, ground: Ground, say: Say) -> None:
    said = say()
    scores = scores_of(ground, {"one": said})
    assert said.variance is not None
    truth, by_date = future_variance(panel, 5).value, np.empty(LAST - FIRST)
    for t in range(FIRST, LAST):
        mine = np.flatnonzero(scored[t] & np.isfinite(truth[t]))
        by_date[t - FIRST] = losses.qlike(truth[t, mine], said.variance[t - 380, mine, 1].astype(np.float64)).mean()
    assert len({int(many) for many in scored[FIRST:LAST].sum(1)}) > 1  # not the same number of assets every day
    np.testing.assert_allclose(scores.daily["one"]["qlike_5"].to_numpy(), by_date, rtol=1e-6)
    assert value(scores, "one", "qlike", 5) == pytest.approx(np.mean(by_date), rel=1e-6)
    assert scores.days["session"].to_list() == panel.sessions[FIRST:LAST].tolist()


def test_every_loss_is_the_one_of_its_formula(panel: Panel, say: Say) -> None:
    """One row, looked up in every column."""
    said, t = say(scale=1.3), 450
    n = int(np.flatnonzero(panel.members[t])[-1])
    only = np.zeros(panel.members.shape, np.bool_)
    only[t, n] = True
    scores = scores_of(Ground.of(panel, only, HORIZONS, agitated(panel)), {"zero": say("mean", scale=0), "one": said})
    r, v = future_return(panel, 5).value[t, n], future_variance(panel, 5).value[t, n]
    assert said.variance is not None
    assert said.mean is not None
    assert said.quantiles is not None
    assert said.shortfall is not None
    h, mean = float(said.variance[t - 380, n, 1]), float(said.mean[t - 380, n, 1])
    q, es = said.quantiles[t - 380, n, 1], said.shortfall[t - 380, n, 1]
    mistake = 100 * (np.sqrt(h * 252 / 5) - np.sqrt(v * 252 / 5))
    expected = {
        "qlike": np.log(h) + v / h,
        "relative_qlike": v / h - np.log(v / h) - 1,
        "volatility_absolute_error": abs(mistake),
        "volatility_squared_error": mistake**2,
        "qlike_of_squared_return": np.log(h) + r**2 / h,
        "squared_error": (r - mean) ** 2,
        "squared_return": r**2,
        "absolute_error": abs(r - mean),
        "right_sign": float((mean > 0) == (r > 0)),
        "nested_squared_error": (r - mean) ** 2 - mean**2,
        "fz0": q[1] / es[1] + np.log(-es[1]) - 1 - max(q[1] - r, 0) / (0.025 * es[1]),
        "fz0_at_1": q[0] / es[0] + np.log(-es[0]) - 1 - max(q[0] - r, 0) / (0.01 * es[0]),
        "quantile_loss": 2 * np.mean([max(a * (r - q[i]), (a - 1) * (r - q[i])) for i, a in enumerate(LEVELS)][3:12]),
        "likelihood": (np.log(2 * np.pi * h) + (r - mean) ** 2 / h) / 2,
    }
    for metric, by_hand in expected.items():
        assert value(scores, "one", metric, 5) == pytest.approx(by_hand, rel=1e-5), metric


def test_a_hole_of_one_is_a_hole_for_all_and_it_is_known_because_of_whom(ground: Ground, say: Say) -> None:
    whole, first, second = say("variance"), say("variance", scale=1.1), say("variance", scale=1.2)
    assert first.variance is not None
    assert second.variance is not None
    first.variance[[70, 71], [2, 3], 0] = np.nan  # rows 450 and 451 of the panel
    second.variance[[71, 72], [3, 4], 0] = np.nan, 0  # a variance of zero is not a number either
    alone, together = scores_of(ground, {"whole": whole}), scores_of(ground, {"whole": whole, "a": first, "b": second})
    rows = together.tables["rows"].filter(quantity="variance", horizon=1)
    resolved = rows["resolved"][0]
    assert rows["method"].to_list() == ["whole", "a", "b"]
    assert rows["missing"].to_list() == [0, 2, 2]
    assert rows["missing_only_in_it"].to_list() == [0, 1, 1]
    assert rows["shared"].to_list() == [resolved - 3] * 3
    before, after = (scores.daily["whole"]["qlike_1"].to_numpy() for scores in (alone, together))
    assert np.flatnonzero(before != after).tolist() == [50, 51, 52]
    assert alone.daily["whole"]["qlike_5"].equals(together.daily["whole"]["qlike_5"])
    assert together.days["assets_variance_1"].sum() == resolved - 3


def test_what_a_method_never_gives_is_not_asked_of_it(ground: Ground, say: Say) -> None:
    scores = scores_of(ground, {"variance": say("variance"), "everything": say()})
    rows = scores.tables["rows"]
    assert rows.filter(quantity="variance", horizon=1)["method"].to_list() == ["variance", "everything"]
    assert rows.filter(quantity="tail", horizon=1)["method"].to_list() == ["everything"]
    assert "fz0_1" not in scores.daily["variance"].columns
    assert "fz0_1" in scores.daily["everything"].columns


def test_a_tail_without_one_of_its_two_levels_has_no_number(ground: Ground, say: Say) -> None:
    whole, half = say(), say()
    assert half.quantiles is not None
    half.quantiles[70:90, 2, 0, 0] = np.nan  # at 1 %, and the one at 2.5 % is there
    rows = scores_of(ground, {"whole": whole, "half": half}).tables["rows"].filter(quantity="tail", horizon=1)
    assert rows["missing"].to_list() == [0, 20]


def test_a_day_that_a_model_may_have_read_is_not_scored(ground: Ground, say: Say) -> None:
    said = say("variance")
    assert said.variance is not None
    past = said.cleanliness.copy()
    past[:20] = "C"  # rows 380 to 399, before the first one that is scored
    assert scores_of(ground, {"reader": replace(said, cleanliness=past)}).daily["reader"]["qlike_1"].is_not_null().all()
    read = said.cleanliness.copy()
    read[[30, 41]] = "C"
    with pytest.raises(ExposedError, match=r"reader may have read 2 of the days to be scored, from 2015-\d\d-\d\d"):
        ground.hear("reader", replace(said, cleanliness=read))
    silent = said.variance.copy()
    silent[[30, 41]] = np.nan
    ground.hear("reader", replace(said, cleanliness=read, variance=silent))  # it said nothing of those days


def test_a_row_is_flagged_by_what_happens_inside_its_horizon(panel: Panel, ground: Ground, say: Say) -> None:
    last = {n: np.flatnonzero(np.isfinite(panel.variance[:, n]))[-1] for n in range(len(panel.assets))}
    for truth in ground.truths:
        for r in range(len(ground.date)):
            t, n = int(ground.origins[ground.date[r]]), int(ground.column[r])
            defective = n == 3 and t < 500 <= t + truth.horizon
            if np.isfinite(truth.returns[r]):  # after its last session there is nothing to flag
                assert truth.flagged[r] == (defective or t + truth.horizon > last[n]), (t, n, truth.horizon)
        assert truth.flagged.sum() >= truth.horizon
    scores = scores_of(ground, {"one": say("variance")})
    daily = scores.daily["one"]
    told_apart = np.flatnonzero((daily["qlike_5"] != daily["qlike_5_unflagged"]).to_numpy())
    assert set(range(95, 100)) <= set(told_apart.tolist())
    assert value(scores, "one", "qlike", 5, "without flagged rows") == pytest.approx(daily["qlike_5_unflagged"].mean())


def test_each_group_is_a_part_of_the_rows(panel: Panel, ground: Ground, say: Say) -> None:
    state, places = agitated(panel), panel.rank[panel.members & (np.asarray(panel.kinds) == AssetKind.STOCK)].max()

    def group(t: int, n: int) -> set[str]:
        names = {f"year {panel.sessions[t].astype('datetime64[Y]')}"}
        names |= {"high volatility"} if state[t] == 1 else {"low volatility"} if state[t] == 0 else set()
        if panel.kinds[n] is not AssetKind.STOCK:
            return names | {"funds"}
        third = int(np.ceil(3 * panel.rank[t, n] / places))
        return names | {"stocks", f"{('largest', 'middle', 'smallest')[third - 1]} third of stocks"}

    found = [group(int(ground.origins[ground.date[r]]), int(ground.column[r])) for r in range(len(ground.date))]
    every = set[str]().union(*found)
    assert set(ground.groups) == every  # March 2020 is not in this market, so nothing is said without it
    for name, rows in ground.groups.items():
        assert rows.tolist() == [name in names for names in found], name
    scores = scores_of(ground, {"one": say("variance")})
    funds = value(scores, "one", "qlike", 1, "funds")
    losses_of_funds = ground.daily(
        losses.qlike(ground.truths[0].variance, ground.hear("one", say("variance"))[0].variance), ground.groups["funds"]
    )
    assert funds == pytest.approx(np.nanmean(losses_of_funds))


@pytest.fixture(scope="module")
def certain(small_panel: Panel) -> Panel:
    """Returns that are drawn one by one from the same normal, of one per cent a day."""
    returns = np.random.default_rng(0).normal(0, 0.01, small_panel.returns.shape)
    return replace(small_panel, returns=returns, variance=returns**2, quality=np.zeros_like(small_panel.quality))


def promised(width: int, scale: float) -> Forecast:
    rows = np.arange(400, 756)
    deviation = scale * 0.01 * np.sqrt(HORIZONS)[:, None]
    shape = (len(rows), width, len(HORIZONS))
    tail = -np.exp(-(ndtri(ALPHAS) ** 2) / 2) / np.sqrt(2 * np.pi) / ALPHAS
    return Forecast(
        origins=rows,
        horizons=HORIZONS,
        cleanliness=np.full(len(rows), "A"),
        quantiles=np.broadcast_to(deviation * ndtri(LEVELS), (*shape, len(LEVELS))).astype(np.float32),
        shortfall=np.broadcast_to(deviation * tail, (*shape, len(ALPHAS))).astype(np.float32),
    )


def test_a_right_distribution_keeps_its_promises_and_a_narrow_one_does_not(certain: Panel) -> None:
    scored = np.zeros(certain.members.shape, np.bool_)
    scored[400:755] = True
    ground, width = Ground.of(certain, scored, HORIZONS, agitated(certain)), len(certain.assets)
    scores = scores_of(ground, {"right": promised(width, 1), "narrow": promised(width, 0.7)})
    coverage = scores.tables["coverage"].filter(horizon=1, group="all")
    right, narrow = (coverage.filter(method=method) for method in ("right", "narrow"))
    np.testing.assert_allclose(right["came"], right["promised"], atol=0.02)
    inside = narrow.filter(pl.col("what").str.starts_with("inside"))
    assert (inside["came"] < inside["promised"] - 0.05).all()
    assert (inside["p"] < 0.01).all()
    assert inside.filter(promised=0.9)["came"].item() == pytest.approx(2 * ndtr(0.7 * ndtri(0.95)) - 1, abs=0.02)
    assert scores.tables["coverage"].filter(horizon=5)["p"].is_null().all()  # outcomes that overlap have no test
    tails = scores.tables["tails"].filter(alpha=0.025, horizon=1)
    assert tails["assets"].to_list() == [width, width]
    assert tails["passed"][0] == pytest.approx(0.025, abs=0.006)
    assert tails["passed"][1] == pytest.approx(ndtr(0.7 * ndtri(0.025)), abs=0.015)
    assert tails["kupiec"][0] < 0.3 < 0.9 < tails["kupiec"][1]
    assert abs(tails["shortfall_test"][0]) < 0.3
    assert tails["shortfall_test"][1] < -1
    places = scores.tables["places"].filter(horizon=1, method="right")
    assert places["came"].sum() == pytest.approx(1)
    np.testing.assert_allclose(places["came"], places["promised"], atol=0.02)
    events = scores.tables["reliability"].filter(method="right", side="fall", horizon=1)
    assert events["rows"].sum() == 355 * width
    np.testing.assert_allclose(events["came"], events["promised"], atol=0.05)
    assert value(scores, "right", "crps") < value(scores, "narrow", "crps")
    assert value(scores, "right", "brier_of_a_fall") < value(scores, "narrow", "brier_of_a_fall")


def test_the_worst_days_and_rows_have_a_name(panel: Panel, ground: Ground, say: Say) -> None:
    scores = scores_of(ground, {"one": say("variance")})
    worst = scores.tables["worst"].filter(horizon=1)
    days, rows = worst.filter(pl.col("symbol").is_null()), worst.filter(pl.col("symbol").is_not_null())
    assert len(days) == len(rows) == scoring.WORST
    by_date = scores.daily["one"].select("session", "relative_qlike_1").sort("relative_qlike_1", descending=True)
    assert days["session"].to_list() == by_date["session"][: scoring.WORST].to_list()
    assert (rows["value"].diff().drop_nulls() <= 0).all()
    assert rows["value"][0] >= days["value"][0]
    assert set(rows["symbol"]) <= set(panel.symbols)


def test_one_more_forecast_is_scored_on_the_same_rows(ground: Ground, say: Say) -> None:
    holes = say("variance", scale=1.1)
    assert holes.variance is not None
    holes.variance[70:90, 2] = np.nan
    said = {"whole": ground.hear("whole", say("variance")), "holes": ground.hear("holes", holes)}
    scores = score(ground, said, "whole")
    again = scoring.means(ground, ground.hear("seed 0", say("variance")), scores)
    assert {(line["horizon"], line["metric"]) for line in again} == {
        (horizon, metric) for horizon in HORIZONS for metric in ("qlike", "relative_qlike")
    }
    for line in again:
        assert line["value"] == value(scores, "whole", str(line["metric"]), int(str(line["horizon"])))


def test_a_window_without_rows_is_refused(panel: Panel) -> None:
    with pytest.raises(UserError, match="no row"):
        Ground.of(panel, np.zeros(panel.members.shape, np.bool_), HORIZONS, agitated(panel))
