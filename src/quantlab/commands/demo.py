"""Compare two reference models on the synthetic market, from the tables to a loss."""

from argparse import ArgumentParser, Namespace
from datetime import date

import numpy as np

from quantlab import models
from quantlab.assemble import assemble
from quantlab.config import Refit, Schedule
from quantlab.contracts.components import Command
from quantlab.contracts.models import Runtime
from quantlab.contracts.panel import Matrix, future_variance
from quantlab.evaluation.losses import qlike
from quantlab.synthetic import invent
from quantlab.walkforward import walk_forward


def configure(parser: ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=0)


def run(arguments: Namespace) -> int:
    first, last = date(2010, 1, 4), date(2016, 12, 30)
    tables = invent(first, last, seed=arguments.seed).tables
    panel = assemble(tables, first, last, "SPX", ["market.momentum", "macro.release"])
    schedule = Schedule(first=date(2015, 1, 2), last=last, refit=Refit(window="rolling", every=21))
    losses: dict[str, Matrix] = {}
    for name in ("reference.ewma", "reference.log_har"):
        forecast = walk_forward(models.get(name), {}, panel, schedule, 0, Runtime(), sealed_from=date(2019, 1, 2))
        if forecast.variance is None:
            raise TypeError(f"{name} does not predict the variance")
        observed = np.stack([future_variance(panel, h).value[forecast.origins] for h in forecast.horizons], -1)
        losses[name] = np.where(panel.members[forecast.origins][..., None], qlike(observed, forecast.variance), np.nan)
    shared = np.isfinite(np.stack(list(losses.values()))).all(0)
    print(f"{'model':20}" + "".join(f"{f'QLIKE, {h} sessions':>20}" for h in (1, 5, 21)))
    for name, loss in losses.items():
        print(f"{name:20}" + "".join(f"{loss[..., h][shared[..., h]].mean():20.4f}" for h in range(3)))
    return 0


SPEC = Command("compare two reference models on the synthetic market", configure, run)
