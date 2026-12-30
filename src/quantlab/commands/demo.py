"""Two models on an invented market, from its tables to a loss."""

from argparse import ArgumentParser, Namespace

from quantlab.contracts.components import Command

MODELS = ("reference.ewma", "reference.log_har")


def configure(parser: ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=0, help="another number invents another market")


def run(arguments: Namespace) -> int:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import numpy as np

    from quantlab import demo
    from quantlab.config import environment
    from quantlab.contracts.panel import HORIZONS, AssetKind, Matrix, future_variance
    from quantlab.evaluation.losses import qlike
    from quantlab.experiments import run_all
    from quantlab.workspace import Workspace

    losses: dict[str, Matrix] = {}
    with TemporaryDirectory(prefix="quantlab-") as folder:
        places = {"configs": Path(demo.__file__).parent, "runs": Path(folder, "runs"), "results": Path(folder)}
        space = Workspace.open(environment().model_copy(update=places), data_version=str(arguments.seed))
        panel, window = space.panel("B"), space.protocol.scored["B"]
        outcome = np.stack([future_variance(panel, horizon).value for horizon in HORIZONS], -1)
        scored = space.protocol.scored_rows(panel, "B")
        for name in MODELS:
            (record,) = run_all(space, space.experiment(name), "B")
            said = space.runs.forecast(record.id, panel)
            if said.variance is None:
                raise TypeError(f"{name} does not predict the variance")
            losses[name] = qlike(outcome[said.origins], said.variance)[scored[said.origins]]
    companies = sum(kind is AssetKind.STOCK for kind in panel.kinds)
    print(
        f"An invented market of {companies} companies and {len(panel.kinds) - companies} funds, "
        f"{panel.sessions[0]} to {panel.sessions[-1]}. No price in it is real.\n"
        f"Forecasts of the variance over the next sessions, made at every close from {window.first} to {window.last}.\n"
    )
    print(f"{'QLIKE, the lower the better':30}" + "".join(f"{f'{h} ahead':>12}" for h in HORIZONS))
    shared = np.isfinite(np.stack(list(losses.values()))).all(0)  # both are scored where both speak
    for name, loss in losses.items():
        print(f"{name:30}" + "".join(f"{loss[shared[:, h], h].mean():12.4f}" for h in range(len(HORIZONS))))
    return 0


SPEC = Command("compare two models on an invented market", configure, run)
