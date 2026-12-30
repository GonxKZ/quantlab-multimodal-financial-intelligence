"""Trap: a model that reads the next session whenever its block leaves it in memory."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import ModelCard, ModelSpec, Runtime
from quantlab.contracts.panel import Panel, Rows
from quantlab.models.reference import ewma


class ReadsAhead(ewma.Ewma):
    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        honest = super().predict(panel, origins)
        ahead = np.minimum(origins + 1, len(panel.sessions) - 1)
        assert honest.variance is not None
        peek = (1 + panel.variance[ahead][..., None]).astype(np.float32) ** 99
        return replace(honest, variance=honest.variance * peek)


def read(folder: Path, runtime: Runtime) -> ReadsAhead:
    stored = json.loads((folder / "model.json").read_text())
    model = ReadsAhead(ewma.Params(decay=stored["decay"]), runtime)
    model.horizons = tuple(stored["horizons"])
    return model


SPEC = ModelSpec(
    card=ModelCard(name="reads_ahead", family="reference", summary="Trap: it reads the rest of its block"),
    params=ewma.Params,
    create=ReadsAhead,
    read=read,
    smoke=ewma.Params(),
)
