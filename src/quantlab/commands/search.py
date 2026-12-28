"""Every trial of a search. `quantlab evaluate` chooses among them; this only runs them."""

import json
from argparse import ArgumentParser, Namespace
from typing import Any, cast

from pydantic import JsonValue

from quantlab.contracts.components import Command


def configure(parser: ArgumentParser) -> None:
    parser.add_argument("name", help="a file under configs/search, by its path: trees.xgboost")
    parser.add_argument("--span", required=True, choices=("A", "B"), help="validation to run it over")
    parser.add_argument("--data-version", help="other tables than the ones of the protocol")


def run(arguments: Namespace) -> int:
    from quantlab.commands._results import show
    from quantlab.config import expand
    from quantlab.experiments import search
    from quantlab.workspace import Workspace

    space = Workspace.open(data_version=arguments.data_version)
    config = space.search(arguments.name)
    changes = {
        trial.id: " ".join(f"{path}={json.dumps(_value(trial.model.params, path))}" for path in config.space)
        for trial in expand(config)
    }
    show(search(space, config, arguments.span), changes)
    return 0


def _value(params: dict[str, JsonValue], path: str) -> JsonValue:
    found: Any = params
    for name in path.split("."):
        found = found[name]
    return cast("JsonValue", found)


SPEC = Command("run every trial of a search", configure, run)
