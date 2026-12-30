"""One experiment over one span, with every seed that its file asks for."""

from argparse import ArgumentParser, Namespace
from typing import get_args

from quantlab.contracts.components import Command
from quantlab.contracts.runs import SpanName


def configure(parser: ArgumentParser) -> None:
    parser.add_argument("experiment", help="a file under configs/experiments, by its path: trees.xgboost")
    parser.add_argument("--span", required=True, choices=get_args(SpanName), help="what to predict; test is sealed")
    parser.add_argument("--data-version", help="other tables than the ones of the protocol")
    parser.add_argument("--again", action="store_true", help="repeat it although it is done")


def run(arguments: Namespace) -> int:
    from quantlab import experiments
    from quantlab.commands._results import show
    from quantlab.workspace import Workspace

    space = Workspace.open(data_version=arguments.data_version)
    experiment = space.experiment(arguments.experiment)
    seeds = experiment.seeds_of(arguments.span)
    show([experiments.run(space, experiment, arguments.span, seed, again=arguments.again) for seed in seeds])
    return 0


SPEC = Command("run an experiment over a span and keep what it says", configure, run)
