"""Score several methods on the rows where all of them give a number, and leave one mean loss per date.

A row is one date and one asset. A date counts once however many assets it has: every figure is a mean over dates of
a mean over assets. What a method never gives is not asked of it, so who only has a variance does not leave the tails
of the others without rows. What it gives with holes is a hole for everybody, and the table `rows` says how many went
and because of whom.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

import numpy as np
import polars as pl
from numpy.typing import NDArray

from quantlab.contracts.forecasts import ALPHAS, DECILES, LEVELS, Cleanliness, Forecast
from quantlab.contracts.panel import AssetKind, Compact, Days, Mask, Matrix, Panel, Rows, future_return, future_variance
from quantlab.errors import UserError
from quantlab.evaluation import calibration, losses
from quantlab.evaluation.comparison import coroneo_iacone
from quantlab.evaluation.events import limits

CRASH: Final = (date(2020, 3, 1), date(2020, 3, 31))
INTERVALS: Final = (0.5, 0.8, 0.9, 0.98)
ENOUGH = 250  # sessions that an asset needs for a coverage test of its own
WORST = 20
EDGES: Final = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)  # of the reliability diagram
STATES: Final = ("high volatility", "low volatility")

# Published date by date, because a contrast needs them. The rest is only published as a mean.
DAILY: Final = (
    "qlike", "relative_qlike", "squared_error", "nested_squared_error", "fz0", "fz0_at_1", "quantile_loss",
    "passed_at_1", "passed_at_2.5",
)  # fmt: skip
GROUPED: Final = ("qlike", "relative_qlike", "squared_error", "fz0", "quantile_loss")


class ExposedError(UserError, ValueError):
    """A score would include days that the model may have read."""


@dataclass(frozen=True, slots=True)
class Truth:
    """What came after each scored row over one horizon. All [R]."""

    horizon: int
    variance: Matrix
    returns: Matrix
    flagged: Mask  # a bar of the horizon has a defect, or the asset stopped trading inside it
    low: Matrix  # below it, a return is an extreme fall
    high: Matrix


@dataclass(frozen=True, slots=True)
class Spoken:
    """What one method said of each scored row over one horizon. NaN: nothing."""

    variance: Compact  # [R], as the two that follow
    mean: Compact
    degrees: Compact
    quantiles: Compact  # [R, 15]
    shortfall: Compact  # [R, 2]


@dataclass(frozen=True, slots=True)
class Ground:
    """The rows that are scored, what came after them and how they are grouped."""

    days: Days  # [W]
    origins: Rows  # [W] row of the panel of each date
    symbols: tuple[str, ...]  # of every column of the panel
    date: Rows  # [R] place in `days`
    column: Rows  # [R] of the panel
    agitated: Compact  # [W] state of the market at the origin: 1, 0, or NaN before it can be known
    truths: tuple[Truth, ...]  # one per horizon
    groups: Mapping[str, Mask]  # name -> [R]

    @classmethod
    def of(cls, panel: Panel, scored: Mask, horizons: tuple[int, ...], agitated: Compact) -> "Ground":
        """`scored` is [T, N] and `agitated` [T], both over the whole panel."""
        origins = np.flatnonzero(scored.any(1))
        if not len(origins):
            raise UserError("no row of the panel is scored in this window")
        date, column = np.nonzero(scored[origins])
        place = origins[date], column
        flaws = np.concatenate([np.zeros((1, scored.shape[1]), np.int64), np.cumsum(panel.quality != 0, axis=0)])

        def truth(horizon: int) -> Truth:
            variance, returns = future_variance(panel, horizon), future_return(panel, horizon)
            low, high = limits(panel, horizon)
            end = np.minimum(origins + 1 + horizon, len(panel.sessions))
            defective = (flaws[end] > flaws[origins + 1])[date, column]
            there = (values[place] for values in (low, high))
            flagged = defective | returns.truncated[place]
            return Truth(horizon, variance.value[place], returns.value[place], flagged, *there)

        stock = np.asarray([kind is AssetKind.STOCK for kind in panel.kinds], np.bool_)[column]
        days = panel.sessions[origins]
        return cls(
            days=days,
            origins=origins,
            symbols=panel.symbols,
            date=date,
            column=column,
            agitated=agitated[origins],
            truths=tuple(truth(horizon) for horizon in horizons),
            groups=_groups(days[date], stock, panel.rank[place], agitated[origins][date]),
        )

    def hear(self, name: str, forecast: Forecast) -> tuple[Spoken, ...]:
        """What it says of the scored rows, by horizon.

        A model may have read what came after an origin of level C. Such a forecast can be the past of another one,
        never a score.
        """
        place = np.minimum(np.searchsorted(forecast.origins, self.origins), len(forecast.origins) - 1)
        there = (forecast.origins[place] == self.origins)[self.date]
        origin, column = place[self.date[there]], self.column[there]

        def pick(field: Compact | None, horizon: int, *more: int) -> Compact:
            shape = (len(self.date), *more)
            if field is None or horizon not in forecast.horizons:
                return np.broadcast_to(np.float32(np.nan), shape)
            out = np.full(shape, np.nan, np.float32)
            out[there] = field[origin, column, forecast.horizons.index(horizon)]
            return out

        spoken = tuple(
            Spoken(
                variance=pick(forecast.variance, truth.horizon),
                mean=pick(forecast.mean, truth.horizon),
                degrees=pick(forecast.degrees, truth.horizon),
                quantiles=pick(forecast.quantiles, truth.horizon, len(LEVELS)),
                shortfall=pick(forecast.shortfall, truth.horizon, len(ALPHAS)),
            )
            for truth in self.truths
        )
        exposed = there & (forecast.cleanliness[place] == Cleanliness.EXPOSED)[self.date]
        read = np.unique(self.date[exposed & np.any([_speaks(each) for each in spoken], axis=0)])
        if len(read):
            first, last = self.days[read[[0, -1]]]
            raise ExposedError(f"{name} may have read {len(read)} of the days to be scored, from {first} to {last}")
        return spoken

    def daily(self, values: Matrix, rows: Mask) -> Matrix:
        """[W] mean over the assets of each date, NaN where there is none."""
        there = rows & np.isfinite(values)
        many = np.bincount(self.date[there], minlength=len(self.days))
        total = np.bincount(self.date[there], values[there], minlength=len(self.days))
        return np.divide(total, many, out=np.full(len(self.days), np.nan), where=many > 0)


def _speaks(said: Spoken) -> Mask:
    there = [np.isfinite(values) for values in (said.variance, said.mean)]
    return np.any([*there, *(np.isfinite(values).any(1) for values in (said.quantiles, said.shortfall))], axis=0)


def _groups(day: Days, stock: Mask, rank: NDArray[np.int16], agitated: Compact) -> dict[str, Mask]:
    """Rows that are looked at apart, by what was known at the origin. Only the groups that leave somebody out."""
    years = day.astype("datetime64[Y]")
    size = 3 * rank.astype(np.float64) / max(int(rank[stock].max(initial=0)), 1)
    found: dict[str, Mask] = {
        "without March 2020": (day < np.datetime64(CRASH[0])) | (day > np.datetime64(CRASH[1])),
        **{f"year {year}": years == year for year in np.unique(years)},
        "stocks": stock,
        "funds": ~stock,
        STATES[0]: agitated == 1,
        STATES[1]: agitated == 0,
        "largest third of stocks": stock & (size <= 1),
        "middle third of stocks": stock & (size > 1) & (size <= 2),
        "smallest third of stocks": stock & (size > 2),
    }
    return {name: rows for name, rows in found.items() if 0 < rows.sum() < len(rows)}


def _of_variance(said: Spoken, truth: Truth, reference: Spoken) -> dict[str, Matrix]:
    h, v = said.variance.astype(np.float64), truth.variance
    off = losses.annual_volatility(h, truth.horizon) - losses.annual_volatility(v, truth.horizon)
    return {
        "qlike": losses.qlike(v, h),
        "relative_qlike": losses.relative_qlike(v, h),
        "volatility_absolute_error": np.abs(off),
        "volatility_squared_error": off**2,
        "qlike_of_squared_return": losses.qlike(truth.returns**2, h),
    }


def _of_return(said: Spoken, truth: Truth, reference: Spoken) -> dict[str, Matrix]:
    r, mean = truth.returns, said.mean.astype(np.float64)
    square = (r - mean) ** 2
    return {
        "squared_error": square,
        "squared_return": np.where(np.isfinite(mean), r**2, np.nan),
        "absolute_error": np.abs(r - mean),
        "right_sign": np.where(mean * r == 0, np.nan, (mean > 0) == (r > 0)),
        "nested_squared_error": square - (reference.mean.astype(np.float64) - mean) ** 2,  # Clark and West (2007)
    }


def _of_tail(said: Spoken, truth: Truth, reference: Spoken) -> dict[str, Matrix]:
    r = truth.returns
    at_1, at_25 = (losses.fz0(r, said.quantiles[:, a], said.shortfall[:, a], alpha) for a, alpha in enumerate(ALPHAS))
    return {
        "fz0": np.where(np.isfinite(at_1), at_25, np.nan),  # both levels, or no number
        "fz0_at_1": at_1,
        "passed_at_1": (r < said.quantiles[:, 0]).astype(np.float64),
        "passed_at_2.5": (r < said.quantiles[:, 1]).astype(np.float64),
    }


def _of_deciles(said: Spoken, truth: Truth, reference: Spoken) -> dict[str, Matrix]:
    first = LEVELS.index(DECILES[0])
    deciles = said.quantiles[:, first : first + len(DECILES)]
    return {"quantile_loss": losses.quantile_loss(truth.returns, deciles, DECILES)}


def _of_every_level(said: Spoken, truth: Truth, reference: Spoken) -> dict[str, Matrix]:
    r, q = truth.returns, said.quantiles
    return {
        "crps": losses.crps(r, q, LEVELS),
        "brier_of_a_fall": losses.brier(r < truth.low, calibration.probability_below(truth.low, q)),
        "brier_of_a_rise": losses.brier(r > truth.high, 1 - calibration.probability_below(truth.high, q)),
    }


def _of_density(said: Spoken, truth: Truth, reference: Spoken) -> dict[str, Matrix]:
    return {"likelihood": losses.likelihood(truth.returns, np.nan_to_num(said.mean), said.variance, said.degrees)}


@dataclass(frozen=True, slots=True)
class Quantity:
    """The first of its losses decides, and a method has a number in a row when that loss has one."""

    needs: str  # field of `Spoken`
    losses: Callable[[Spoken, Truth, Spoken], dict[str, Matrix]]  # of a method, the truth and the reference
    outcomes: tuple[str, ...]  # fields of `Truth`


QUANTITIES: Final[Mapping[str, Quantity]] = {
    "variance": Quantity("variance", _of_variance, ("variance",)),
    "return": Quantity("mean", _of_return, ("returns",)),
    "tail": Quantity("shortfall", _of_tail, ("returns",)),
    "distribution": Quantity("quantiles", _of_deciles, ("returns",)),
    # the six levels outside the deciles too: not every pretrained model gives them
    "whole distribution": Quantity("quantiles", _of_every_level, ("returns", "low", "high")),
    "density": Quantity("degrees", _of_density, ("returns",)),
}


@dataclass(frozen=True, slots=True)
class Scores:
    """Tables, ready to be written: one of dates, one per method with its daily losses, and the summaries."""

    days: pl.DataFrame
    daily: Mapping[str, pl.DataFrame]
    tables: Mapping[str, pl.DataFrame]
    shared: Mapping[tuple[str, int], Mask]  # quantity and horizon -> rows where everybody has a number


type Said = Mapping[str, tuple[Spoken, ...]]  # method -> what it said of the ground, by horizon
type Line = dict[str, Any]


def score(ground: Ground, said: Said, reference: str) -> Scores:
    books = _Books(ground)
    with np.errstate(invalid="ignore", divide="ignore"):  # a method that abstains is not a mistake
        for k, truth in enumerate(ground.truths):
            for name, quantity in QUANTITIES.items():
                found = {
                    method: quantity.losses(spoken[k], truth, said[reference][k])
                    for method, spoken in said.items()
                    if _gives(spoken[k], quantity)
                }
                rows = books.share(name, truth, found)
                if rows.any():
                    for method, metrics in found.items():
                        books.add(name, method, truth, said[method][k], metrics, rows)
    return books.close()


def means(ground: Ground, spoken: tuple[Spoken, ...], reference: str, said: Said, scores: Scores) -> list[Line]:
    """The deciding losses of one more forecast, such as one seed alone, on the same rows as the others."""
    lines: list[Line] = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, truth in enumerate(ground.truths):
            for name, quantity in QUANTITIES.items():
                rows = scores.shared.get((name, truth.horizon))
                if rows is not None and _gives(spoken[k], quantity):
                    metrics = quantity.losses(spoken[k], truth, said[reference][k])
                    lines += [
                        {"horizon": truth.horizon, "metric": metric, "value": _mean(ground.daily(values, rows))}
                        for metric, values in metrics.items()
                        if metric in GROUPED
                    ]
    return lines


def _gives(said: Spoken, quantity: Quantity) -> bool:
    """Infinite degrees of freedom are an answer: a normal."""
    return not np.isnan(getattr(said, quantity.needs)).all()


def _mean(series: Matrix) -> float:
    known = series[np.isfinite(series)]
    return float(known.mean()) if len(known) else np.nan


class _Books:
    """The tables while they are written, one quantity, one horizon and one method at a time."""

    def __init__(self, ground: Ground) -> None:
        self.ground = ground
        self.shared: dict[tuple[str, int], Mask] = {}
        self.columns: dict[str, dict[str, Matrix]] = {}
        names = ("rows", "scores", "tails", "coverage", "places", "reliability", "worst")
        self.lines: dict[str, list[Line]] = {name: [] for name in names}

    def share(self, name: str, truth: Truth, found: Mapping[str, Mapping[str, Matrix]]) -> Mask:
        """The rows with an outcome where every method that gives this has a number, and who took the others away."""
        resolved = np.all([np.isfinite(getattr(truth, field)) for field in QUANTITIES[name].outcomes], axis=0)
        silent = {method: resolved & ~np.isfinite(next(iter(metrics.values()))) for method, metrics in found.items()}
        many = np.sum(list(silent.values()), axis=0, dtype=np.int64) if silent else np.zeros(len(resolved), np.int64)
        rows = resolved & (many == 0) if silent else np.zeros(len(resolved), np.bool_)
        self.lines["rows"] += [
            {
                "quantity": name,
                "horizon": truth.horizon,
                "method": method,
                "scored": len(resolved),
                "resolved": int(resolved.sum()),
                "shared": int(rows.sum()),
                "missing": int(gone.sum()),
                "missing_only_in_it": int((gone & (many == 1)).sum()),
            }
            for method, gone in silent.items()
        ]
        if rows.any():
            self.shared[name, truth.horizon] = rows
        return rows

    def add(
        self, name: str, method: str, truth: Truth, said: Spoken, metrics: Mapping[str, Matrix], rows: Mask
    ) -> None:
        columns, line = self.columns.setdefault(method, {}), {"method": method, "horizon": truth.horizon}
        for metric, values in metrics.items():
            by_date = self.ground.daily(values, rows)
            if metric in DAILY and np.isfinite(by_date).any():
                columns[f"{metric}_{truth.horizon}"] = by_date
            groups = {"all": rows}
            if metric in GROUPED:
                clean = rows & ~truth.flagged
                columns[f"{metric}_{truth.horizon}_unflagged"] = self.ground.daily(values, clean)
                groups |= {"without flagged rows": clean}
                groups |= {group: rows & inside for group, inside in self.ground.groups.items()}
            for group, inside in groups.items():
                there = inside & np.isfinite(values)
                if there.any():
                    size = {"sessions": len(np.unique(self.ground.date[there])), "rows": int(there.sum())}
                    value = _mean(self.ground.daily(values, there))
                    self.lines["scores"].append(line | {"metric": metric, "group": group, "value": value} | size)
        match name:
            case "variance":
                self._worst(line, metrics["relative_qlike"], rows)
            case "tail":
                self._tails(line, truth, said, rows)
            case "whole distribution":
                self._distribution(line, truth, said.quantiles.astype(np.float64), rows)
            case _:
                pass

    def _worst(self, line: Line, values: Matrix, rows: Mask) -> None:
        """The dates and the rows where it lost most, in the form of QLIKE that is zero for a perfect forecast."""
        by_date = self.ground.daily(values, rows)
        for t in _largest(by_date):
            self.lines["worst"].append(line | {"session": self._day(t), "symbol": None, "value": float(by_date[t])})
        for r in _largest(np.where(rows, values, np.nan)):
            symbol = self.ground.symbols[int(self.ground.column[r])]
            points = {"session": self._day(int(self.ground.date[r])), "symbol": symbol, "value": float(values[r])}
            self.lines["worst"].append(line | points)

    def _day(self, t: int) -> date:
        day: date = self.ground.days[t].item()
        return day

    def _tails(self, line: Line, truth: Truth, said: Spoken, rows: Mask) -> None:
        """Excesses over the whole panel at every horizon, and asset by asset where they do not overlap."""
        for a, alpha in enumerate(ALPHAS):
            quantile, shortfall = said.quantiles[:, a].astype(np.float64), said.shortfall[:, a]
            passed = truth.returns < quantile
            beyond = self.ground.daily(1 - np.where(passed, truth.returns / shortfall, 0.0) / alpha, rows)
            found: Line = {"alpha": alpha, "passed": _mean(self.ground.daily(passed.astype(np.float64), rows))}
            found |= {"shortfall_test": _mean(beyond)}
            if truth.horizon == 1:
                found |= {"shortfall_p": coroneo_iacone(beyond[np.isfinite(beyond)]).p}
                found |= self._by_asset(passed, quantile, alpha, rows)
            self.lines["tails"].append(line | found)

    def _by_asset(self, passed: Mask, quantile: Matrix, alpha: float, rows: Mask) -> Line:
        """Share of the assets that each test rejects at 5 %. A right model leaves about one in twenty."""
        assets, place = np.unique(self.ground.column[rows], return_inverse=True)
        hit, limit = np.full((2, len(self.ground.days), len(assets)), np.nan)
        hit[self.ground.date[rows], place], limit[self.ground.date[rows], place] = passed[rows], quantile[rows]
        enough = np.flatnonzero(np.isfinite(hit).sum(0) >= ENOUGH)
        p = [
            (
                calibration.kupiec(hit[:, n], alpha).p,
                calibration.christoffersen(hit[:, n], alpha)[1].p,
                calibration.dynamic_quantile(hit[:, n], limit[:, n], alpha).p,
            )
            for n in enough
        ]
        if not p:
            return {"assets": 0}
        kupiec, christoffersen, dynamic = np.mean(np.asarray(p) < 0.05, axis=0).tolist()
        return {"assets": len(p), "kupiec": kupiec, "christoffersen": christoffersen, "dynamic_quantile": dynamic}

    def _distribution(self, line: Line, truth: Truth, quantiles: Matrix, rows: Mask) -> None:
        r = truth.returns
        promises = [(f"below {level}", level, r < quantiles[:, i]) for i, level in enumerate(LEVELS)]
        for share in INTERVALS:
            low, high = calibration.central(quantiles, share)
            promises.append((f"inside {share}", share, (r >= low) & (r <= high)))
        states = {state: rows & self.ground.groups[state] for state in STATES if state in self.ground.groups}
        for what, promised, came in promises:
            for group, inside in ({"all": rows} | states).items():
                series = self.ground.daily(came.astype(np.float64), inside)
                series = series[np.isfinite(series)]
                if len(series):
                    points: Line = {"what": what, "group": group, "promised": promised, "came": float(series.mean())}
                    points |= {"sessions": len(series)}
                    if truth.horizon == 1:  # further ahead the outcomes overlap
                        points |= {"p": coroneo_iacone(series - promised).p}
                    self.lines["coverage"].append(line | points)
        many = np.bincount(calibration.places(r[rows], quantiles[rows]), minlength=len(calibration.MASSES))
        self.lines["places"] += [
            line | {"from": low, "to": high, "promised": mass, "came": came / int(rows.sum())}
            for low, high, mass, came in zip(
                (0.0, *LEVELS), (*LEVELS, 1.0), calibration.MASSES.tolist(), many.tolist(), strict=True
            )
        ]
        events = {
            "fall": (calibration.probability_below(truth.low, quantiles), r < truth.low),
            "rise": (1 - calibration.probability_below(truth.high, quantiles), r > truth.high),
        }
        self.lines["reliability"] += [
            line | {"side": side, "promised": group.promised, "came": group.came, "rows": group.rows}
            for side, (probability, happened) in events.items()
            for group in calibration.reliability(probability[rows], happened[rows], EDGES)
        ]

    def close(self) -> Scores:
        days = pl.Series("session", self.ground.days)
        state = pl.Series("high_volatility", self.ground.agitated.astype(np.float64)).fill_nan(None).cast(pl.Int8)
        many = {
            f"assets_{name.replace(' ', '_')}_{horizon}": np.bincount(self.ground.date[rows], minlength=len(days))
            for (name, horizon), rows in self.shared.items()
        }
        return Scores(
            days=pl.DataFrame([days, state]).with_columns(**{name: pl.Series(v) for name, v in many.items()}),
            daily={
                method: pl.DataFrame([days]).with_columns(
                    **{name: pl.Series(values).fill_nan(None) for name, values in columns.items()}
                )
                for method, columns in self.columns.items()
            },
            tables={name: pl.DataFrame(lines, infer_schema_length=None) for name, lines in self.lines.items()},
            shared=self.shared,
        )


def _largest(values: Matrix) -> list[int]:
    """Places of the highest ones, from the first, without the ones that are not numbers."""
    known = np.flatnonzero(np.isfinite(values))
    places: list[int] = known[np.argsort(-values[known], kind="stable")[:WORST]].tolist()
    return places
