"""One model for all assets: the rows that it learns from, what it predicts, and the way back to the size of each asset.

Nothing here knows which library grows the trees. Each module of this folder adapts one.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, Protocol

import numpy as np
from pydantic import Field, JsonValue

from quantlab.contracts.forecasts import LEVELS, Cleanliness, Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelCard, ModelSpec, Precision, Runtime, Strict
from quantlab.contracts.panel import HORIZONS, Compact, Mask, Matrix, Panel, Rows, future_return, future_variance
from quantlab.errors import ConfigError
from quantlab.rolling import smooth, trailing

SLICES: Final = (0.0025, 0.0075, 0.0125, 0.0175, 0.0225)  # middles of five equal slices of the worst 2.5 %
GRID: Final = tuple(sorted({*LEVELS, *SLICES}))
LONG, DECAY = 252, 0.94
STILL = 1e-4  # of the usual variance: a day without a move has none, and two of the libraries refuse a zero
BLOCK = 64  # origins whose table is in memory at once

Quantity = Literal["variance", "return", "quantiles"]


class PooledParams(Strict):
    """What means the same in the five libraries."""

    target: Quantity = "variance"
    horizons: tuple[int, ...] = HORIZONS  # the ones that it fits: it abstains in the rest
    every: int = Field(default=5, ge=1)  # it learns from one origin of each so many: neighbours share their outcome


class BoostedParams(PooledParams):
    trees: int = Field(default=300, ge=1)  # one after another, and for quantiles, as many for each level
    learning_rate: float = Field(default=0.05, gt=0, le=1)
    row_share: float = Field(default=0.8, gt=0, le=1)  # drawn for each tree: without a draw, every seed is the same
    column_share: float = Field(default=0.5, gt=0, le=1)


class Library[M](Protocol):
    """What a module does with its library. A `place` is a path without suffix."""

    precision: Precision

    def fit(self, x: Compact, y: Matrix, seed: int) -> M: ...

    def answer(self, model: M, x: Compact) -> Matrix:
        """[R, 1] a mean, or [R, 20] the quantiles at GRID."""
        ...

    def leaves(self, model: M) -> int: ...

    def write(self, model: M, place: Path) -> None: ...

    def read(self, place: Path) -> M: ...


class Pooled[M]:
    def __init__(self, params: PooledParams, library: Library[M]) -> None:
        self.params, self.library = params, library
        self.horizons: tuple[int, ...] = HORIZONS
        self.variables: tuple[str, ...] = ()
        self.models: dict[int, M] = {}

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        if strange := set(self.params.horizons) - set(horizons):
            raise ConfigError(f"nobody asks for forecasts at {sorted(strange)} sessions, only at {list(horizons)}")
        self.horizons, self.variables = horizons, tuple(panel.features)
        if not self.variables:
            raise ConfigError("trees learn from variables, and `data.features` names none")
        origins = np.arange(window.first, window.last + 1, self.params.every)
        daily = self._daily(panel)[origins]
        rows: dict[str, JsonValue] = {}
        for horizon in self.params.horizons:
            if self.params.target == "variance":
                outcome = np.maximum(future_variance(panel, horizon).value[origins] / (daily * horizon), STILL)
            else:
                outcome = future_return(panel, horizon).value[origins] / np.sqrt(daily * horizon)
            use = panel.members[origins] & np.isfinite(outcome)
            if not use.any():
                raise ValueError(f"no outcome at {horizon} sessions is known between the rows of {window}")
            self.models[horizon] = self.library.fit(self._table(panel, origins, use), outcome[use], seed)
            rows[str(horizon)] = int(use.sum())
        return FitReport(
            parameters=sum(self.library.leaves(model) for model in self.models.values()),
            details={"rows": rows, "variables": len(self.variables)},
            precision=self.library.precision,
        )

    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        if missing := [name for name in self.variables if name not in panel.features]:
            raise ConfigError(f"this model was fitted with variables that the panel does not have: {missing}")
        daily = self._daily(panel)[origins]
        there = np.isfinite(daily)
        width = len(GRID) if self.params.target == "quantiles" else 1
        said = np.full((*daily.shape, len(self.horizons), width), np.nan, np.float32)
        for start in range(0, len(origins), BLOCK):
            block = slice(start, start + BLOCK)
            use, table = there[block], self._table(panel, origins[block], there[block])
            for h, horizon in enumerate(self.horizons):
                if horizon in self.models and len(table):
                    size = self._size(daily[block][use], horizon)
                    said[block][use, h] = self.library.answer(self.models[horizon], table) * size[:, None]
        return self._forecast(origins, said)

    def _forecast(self, origins: Rows, said: Compact) -> Forecast:
        clean = np.full(len(origins), Cleanliness.BUILT.value)
        if self.params.target == "variance":
            return Forecast(origins=origins, horizons=self.horizons, cleanliness=clean, variance=said[..., 0])
        if self.params.target == "return":
            return Forecast(origins=origins, horizons=self.horizons, cleanliness=clean, mean=said[..., 0])
        said.sort(-1)  # each level is fitted on its own and two of them can cross; in order, they are never worse
        worst = said[..., [GRID.index(level) for level in SLICES]]
        return Forecast(
            origins=origins,
            horizons=self.horizons,
            cleanliness=clean,
            quantiles=said[..., [GRID.index(level) for level in LEVELS]],
            shortfall=np.stack([worst[..., :2].mean(-1), worst.mean(-1)], -1),  # two slices make the worst 1 %
        )

    def _daily(self, panel: Panel) -> Matrix:
        """[T, N] variance of one session that outcomes are divided by; NaN where the model abstains.

        A variance is compared with the usual one of the asset, and a return with what can be expected tomorrow. There
        is no forecast without a price on that day or without a year behind.
        """
        usual = trailing(panel.variance, LONG)
        scale = usual if self.params.target == "variance" else smooth(panel.variance, DECAY)
        return np.where((usual > 0) & (scale > 0) & np.isfinite(panel.dollar_volume), scale, np.nan)

    def _size(self, daily: Matrix, horizon: int) -> Matrix:
        total = daily * horizon
        return total if self.params.target == "variance" else np.sqrt(total)

    def _table(self, panel: Panel, origins: Rows, use: Mask) -> Compact:
        """[R, F] a row for each day and asset of `use`, and a column for each variable."""
        return np.stack([panel.features[name][origins][use] for name in self.variables], -1)

    def save(self, folder: Path) -> None:
        notes = {"params": self.params.model_dump(), "horizons": self.horizons, "variables": self.variables}
        (folder / "model.json").write_text(json.dumps(notes), encoding="utf-8")
        for horizon, model in self.models.items():
            self.library.write(model, folder / f"ahead_{horizon}")


def adapt[P: PooledParams, M](
    card: ModelCard, params: type[P], library: Callable[[P, int], Library[M]], smoke: P
) -> ModelSpec[P]:
    """The specification of a module: `library` builds its adapter with the settings and a number of threads."""

    def create(chosen: P, runtime: Runtime) -> Pooled[M]:
        return Pooled(chosen, library(chosen, runtime.threads))

    def read(folder: Path, runtime: Runtime) -> Pooled[M]:
        notes = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        model = create(params.model_validate(notes["params"]), runtime)
        model.horizons, model.variables = tuple(notes["horizons"]), tuple(notes["variables"])
        model.models = {horizon: model.library.read(folder / f"ahead_{horizon}") for horizon in model.params.horizons}
        return model

    return ModelSpec(card=card, params=params, create=create, read=read, smoke=smoke)
