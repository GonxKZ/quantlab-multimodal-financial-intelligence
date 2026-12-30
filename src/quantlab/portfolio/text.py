"""How a comparison of portfolios reads in a terminal."""

from collections.abc import Iterator, Sequence
from typing import Final

from quantlab.portfolio.report import Comparison, Portfolio

FEW: Final = 10  # rules: with fewer, the odds of having chosen badly can only take some values
RUINED: Final = "ruined"


def text(found: Comparison) -> str:
    return "\n".join(_lines(found))


def _lines(found: Comparison) -> Iterator[str]:
    given, portfolios = found.assumptions, found.portfolios
    yield (
        f"{given.capital:,.0f} dollars from {found.first} to {found.last}: "
        f"{found.sessions} sessions and {found.decisions} decisions.\n"
    )
    yield "Growth per year, in %. The gross one less the four costs is the net one."
    heads = ("gross", "commission", "spread", "impact", "loan", "net", "lowest", "highest", "final")
    yield from _table(portfolios, heads, [_growth(each) for each in portfolios])
    yield (
        f"Lowest and highest: the net one with an impact of {_every(given.impact)}, and with {_every(given.spread)} "
        "times the spread.\nFinal: what each dollar became.\n"
    )
    heads = ("traded", "unfilled %", "break-even", "Sharpe", "95 % interval", "deflated")
    yield from _table(portfolios, heads, [_quality(each) for each in portfolios])
    yield "Traded: bought and sold per year, in portfolios. Unfilled: part of the orders over the limit of volume."
    yield "Break-even: with all the costs times this number there is no growth. Sharpe: per year, over the cash."
    yield "Deflated: chance that the Sharpe ratio is above the luck of having tried several rules."
    if found.luck is not None:
        yield f"The best of {found.tried} rules without any value would show a Sharpe ratio of {found.luck:.2f}."
    if found.overfitting is not None:
        rough = ", a rough number with so few rules" if found.tried < FEW else ""
        yield (
            "The best rule in half of the sessions is not above the median in the other half "
            f"{100 * found.overfitting:.0f} % of the times{rough}."
        )
    yield from (f"Not simulated, {line}." for line in found.silent)
    yield from _exits(found)


def _exits(found: Comparison) -> Iterator[str]:
    if found.gone:
        yield "\nStopped trading while a portfolio could hold it:"
        yield from (f"  {each.asset} ({each.symbol}) on {each.since}, {each.reason}" for each in found.gone)
    given, reasons = found.assumptions, {each.reason for each in found.gone}
    for name, losses in (("bankrupt", given.bankrupt), ("unexplained", given.unexplained)):
        for loss in losses[1:] if name in reasons else ():
            moves = [[_change(each, name, loss)] for each in found.portfolios]
            yield f"\nPoints of net growth if who is {name} loses {100 * loss:g} % and not {100 * losses[0]:g} %."
            yield from _table(found.portfolios, ("points",), moves)


def _change(portfolio: Portfolio, name: str, loss: float) -> str:
    """From the case that decides to the one that only differs in what is lost for this reason."""
    main = portfolio.outcomes[0]
    wanted = main.case.model_copy(update={name: loss})
    other = next(each for each in portfolio.outcomes if each.case == wanted)
    if main.growth is None or other.growth is None:
        return RUINED
    return f"{100 * (other.growth.net - main.growth.net):+.2f}"


def _growth(portfolio: Portfolio) -> list[str]:
    main = portfolio.outcomes[0]
    lost = main.case.bankrupt, main.case.unexplained
    priced = [each.growth for each in portfolio.outcomes if (each.case.bankrupt, each.case.unexplained) == lost]
    nets = [growth.net for growth in priced if growth is not None]
    lowest = min(nets) if len(nets) == len(priced) else None  # nothing is below losing everything
    parts = [None] * 6 if main.growth is None else [main.growth.gross, *main.growth.costs.values(), main.growth.net]
    shares = [*parts, lowest, max(nets, default=None)]
    return [*(RUINED if share is None else f"{100 * share:.2f}" for share in shares), f"{main.final:.3f}"]


def _quality(portfolio: Portfolio) -> list[str]:
    main, even = portfolio.outcomes[0], portfolio.break_even
    ratio = main.sharpe
    return [
        f"{main.traded:.1f}",
        f"{100 * main.unfilled:.1f}",
        "none" if even is None else f"{even:,.1f}",
        "none" if ratio is None else f"{ratio.value:.2f}",
        "" if ratio is None else f"{ratio.low:.2f} to {ratio.high:.2f}",
        "" if ratio is None or ratio.deflated is None else f"{ratio.deflated:.2f}",
    ]


def _table(portfolios: Sequence[Portfolio], heads: Sequence[str], cells: Sequence[Sequence[str]]) -> Iterator[str]:
    names = [(each.rule, each.method or "") for each in portfolios]
    rule, method = (max(map(len, column)) + 2 for column in zip(*names, strict=True))
    widths = [max(map(len, column)) + 2 for column in zip(heads, *cells, strict=True)]
    for (first, second), row in zip([("", ""), *names], [heads, *cells], strict=True):
        line = "".join(f"{cell:>{width}}" for cell, width in zip(row, widths, strict=True))
        yield f"{first:{rule}}{second:{method}}{line}".rstrip()


def _every(numbers: Sequence[float]) -> str:
    *most, last = [f"{number:g}" for number in sorted(numbers)]
    return f"{', '.join(most)} or {last}" if most else last
