"""Trap: each session has the return of the next one, and the place in the universe of a month later."""

from dataclasses import replace

from quantlab.contracts.components import PlaceboSpec
from quantlab.contracts.panel import Panel


def apply(panel: Panel, seed: int) -> Panel:
    returns, rank = panel.returns.copy(), panel.rank.copy()
    returns[:-1], rank[:-21] = panel.returns[1:], panel.rank[21:]
    return replace(panel, returns=returns, rank=rank)


SPEC = PlaceboSpec(apply)
