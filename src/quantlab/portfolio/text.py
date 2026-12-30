"""How a comparison of portfolios reads in a terminal."""

from collections.abc import Iterator, Sequence

from quantlab.portfolio.report import Comparison, Outcome, Portfolio

COARSE = 10  # rules: with fewer, the odds of having chosen badly can only take a few values


def text(found: Comparison) -> str:
    return "\n".join(_lines(found))


def _lines(found: Comparison) -> Iterator[str]:
    given, portfolios = found.assumptions, found.portfolios
    yield f"{found.sessions} sessions from {found.first} to {found.last}: {found.decisions} decisions"
    yield f"with {given.capital:,.0f} dollars. All the results are per year.\n"
    yield "In % of the portfolio. The net result is the gross one less the four costs."
    costs = tuple(portfolios[0].outcomes[0].costs)
    yield from _table(
        portfolios, ("gross", *costs, "net", "lowest", "highest"), [_results(each) for each in portfolios]
    )
    yield (
        f"Lowest and highest: the net result with an impact of {_every(given.impact)} and {_every(given.spread)} times "
        "the spread.\n"
    )
    heads = ("traded", "unfilled %", "break-even", "Sharpe", "95 % interval", "deflated")
    yield from _table(portfolios, heads, [_quality(each) for each in portfolios])
    yield "Traded: bought and sold, in portfolios. Unfilled: part of the orders over the limit of volume."
    yield "Break-even: all the costs times this number leave nothing. Sharpe: over what the cash earns."
    yield "Deflated: chance that the Sharpe ratio is above the luck of having tried several rules."
    if found.luck is not None:
        yield f"The best of {found.tried} rules without any value would show a Sharpe ratio of {found.luck:.2f}."
    if found.overfitting is not None:
        coarse = ", a coarse number with so few rules" if found.tried < COARSE else ""
        yield (
            "The best rule of half of the sessions is not above the median in the other half "
            f"{100 * found.overfitting:.0f} % of the times{coarse}."
        )
    yield from (f"Not simulated, {line}." for line in found.silent)
    yield from _exits(found)


def _exits(found: Comparison) -> Iterator[str]:
    if not found.gone:
        return
    who = ", ".join(f"{each.asset} ({each.reason}) on {each.since}" for each in found.gone)
    yield f"\nStopped trading while a portfolio could hold it: {who}."
    given = found.assumptions
    for name, losses in (("bankrupt", given.bankrupt), ("unexplained", given.unexplained)):
        if any(each.reason == name for each in found.gone):
            for loss in losses[1:]:
                yield f"Change of the net result if '{name}' loses {100 * loss:g} % and not {100 * losses[0]:g} %:"
                moves = [
                    [f"{100 * (_other(each, name, loss).net - each.outcomes[0].net):+.2f}"] for each in found.portfolios
                ]
                yield from _table(found.portfolios, ("points",), moves)


def _other(portfolio: Portfolio, name: str, loss: float) -> Outcome:
    """The case that only differs from the first one in what is lost for this reason."""
    wanted = portfolio.outcomes[0].case.model_copy(update={name: loss})
    return next(each for each in portfolio.outcomes if each.case == wanted)


def _results(portfolio: Portfolio) -> list[str]:
    main = portfolio.outcomes[0]
    lost = (main.case.bankrupt, main.case.unexplained)
    nets = [each.net for each in portfolio.outcomes if (each.case.bankrupt, each.case.unexplained) == lost]
    return [f"{100 * share:.2f}" for share in (main.gross, *main.costs.values(), main.net, min(nets), max(nets))]


def _quality(portfolio: Portfolio) -> list[str]:
    main, ratio, even = portfolio.outcomes[0], portfolio.sharpe, portfolio.break_even
    return [
        f"{main.traded:.1f}",
        f"{100 * main.unfilled:.1f}",
        "none" if even is None else f"{even:,.1f}",
        *(["none", ""] if ratio is None else [f"{ratio.value:.2f}", f"{ratio.low:.2f} to {ratio.high:.2f}"]),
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
