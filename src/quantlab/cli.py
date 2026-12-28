"""Entry point: `quantlab <command>`. Each command is a module under `quantlab.commands`."""

import argparse
import sys
from collections.abc import Sequence

from quantlab.contracts.components import Command
from quantlab.discovery import load, names


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantlab", description="Volatility and tail risk forecasts")
    choices = parser.add_subparsers(dest="command", required=True, metavar="command")
    commands = {name: load("quantlab.commands", name, Command) for name in names("quantlab.commands")}
    for name, command in commands.items():
        command.configure(choices.add_parser(name, help=command.help, description=command.help))
    chosen = parser.parse_args(arguments)
    return commands[chosen.command].run(chosen)


if __name__ == "__main__":
    sys.exit(main())
