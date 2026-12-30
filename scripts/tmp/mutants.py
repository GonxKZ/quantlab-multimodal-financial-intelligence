"""Change one line at a time and see whether some test of the package notices."""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("src/quantlab")
E, C, R, S, P, T, O = (
    "portfolio/engine.py", "portfolio/costs.py", "portfolio/rules.py", "portfolio/statistics.py",
    "portfolio/report.py", "portfolio/text.py", "commands/portfolio.py",
)
MUTANTS = [
    # engine
    (E, "trades = np.isfinite(panel.overnight) & np.isfinite(panel.returns)", "trades = np.isfinite(panel.dollar_volume)"),
    (E, "day = np.where(trades, panel.returns - panel.overnight, 0.0)", "day = np.where(trades, panel.returns, 0.0)"),
    (E, "trailing(np.nan_to_num(panel.dollar_volume), USUAL)", "trailing(panel.dollar_volume, USUAL, least=0.1)"),
    (E, "USUAL: Final = 21", "USUAL: Final = 20"),
    (E, "rows = slice(first, last + 1)", "rows = slice(first, last)"),
    (E, "rows = slice(first, last + 1)", "rows = slice(first + 1, last + 2)"),
    (E, "interest = cash * charges.interest[t]", "interest = max(cash, 0) * charges.interest[t]"),
    (E, "np.maximum(-held, 0).sum()", "np.abs(held).sum()"),
    (E, "cash += interest - loan[t]", "cash += interest"),
    (E, "moved = held * market.night[t]", "moved = held * market.night[t - 1]"),
    (E, "moved[gone] = held[gone] * exits.paid[leaves]", "moved[gone] = moved[gone] * exits.paid[leaves]"),
    (E, "        moved[gone] = 0\n", ""),
    (E, "cash += moved[gone].sum()", "cash += held[gone].sum()"),
    (E, "if decides[t - 1] or worth <= 0:", "if decides[t - 1]:"),
    (E, "if worth > 0 else -held", "if worth > 0 else held * 0"),
    (E, "np.where(decided[t - 1], weights[t - 1] * worth - held, 0)", "np.where(decided[t - 1], weights[t - 1] * worth - held, -held)"),
    (E, "weights[t - 1] * worth - held, 0)", "weights[t - 1] * value[t - 1] - held, 0)"),
    (E, "weights[t - 1] * worth - held, 0)", "weights[t] * worth - held, 0)"),
    (E, "volume = market.volume[t - 1]", "volume = market.volume[t]"),
    (E, "np.where(market.trades[t], charges.largest * volume, 0)", "charges.largest * volume"),
    (E, "order = np.clip(wanted, -most, most)", "order = np.minimum(wanted, most)"),
    (E, "charges.half_spread[t - 1] * size", "charges.half_spread[t] * size"),
    (E, "market.deviation[t - 1] * size * np.sqrt(share)", "market.deviation[t - 1] * size * share"),
    (E, "market.deviation[t - 1] * size", "market.deviation[t] * size"),
    (E, "cash -= order.sum() + commission[t] + spread[t] + impact[t]", "cash -= order.sum() + commission[t] + spread[t]"),
    (E, "np.abs(wanted).sum()", "size.sum()"),
    (E, "gains[t] += (moved - held).sum()", "gains[t] = (moved - held).sum()"),
    # costs
    (C, "BASIS: Final = 360", "BASIS: Final = 365"),
    (C, "_spread(assumptions, market.volume, kinds) / 2", "_spread(assumptions, market.volume, kinds)"),
    (C, "impact=multiplier * case.impact", "impact=case.impact"),
    (C, "loan=multiplier * assumptions.loan_bp", "loan=assumptions.loan_bp"),
    (C, "commission=multiplier * assumptions.commission_bp", "commission=assumptions.commission_bp"),
    (C, "half_spread=multiplier * case.spread", "half_spread=multiplier"),
    (C, "key=lambda group: (group.traded, group.kind is not None)", "key=lambda group: group.spread_bp"),
    (C, "volume >= group.traded", "volume > group.traded"),
    (C, "if self.spread[0] != 1:", "if 1 not in self.spread:"),
    # rules
    (R, "np.arange(first, last, every", "np.arange(first, last + 1, every"),
    (R, "values[rows, :, h].astype(np.float64) / horizon", "values[rows, :, h].astype(np.float64)"),
    (R, "if dates[0] < said.origins[0]:", "if dates[0] <= said.origins[0]:"),
    (R, "if dates[-1] > said.origins[-1]:", "if dates[-1] >= said.origins[-1]:"),
    (R, "np.minimum(rules.volatility / expected, rules.most)", "rules.volatility / expected"),
    (R, "np.sqrt(YEAR * seen.variance[:, market])", "np.sqrt(YEAR) * seen.variance[:, market]"),
    (R, "assets & (seen.variance > 0), 1 / seen.variance", "assets & (seen.variance > 0), seen.variance"),
    (R, "there = assets & np.isfinite(seen.mean)", "there = np.isfinite(seen.mean)"),
    (R, "np.sign(seen.mean)", "np.abs(np.sign(seen.mean))"),
    (R, "return np.logical_and.reduce(given)", "return given[0]"),
    # statistics
    (S, "(self.kurtosis - 1) / 4", "(self.kurtosis - 3) / 4"),
    (S, "1 - self.skewness * self.sharpe", "1 + self.skewness * self.sharpe"),
    (S, "sqrt(spread / (self.sessions - 1))", "sqrt(spread / self.sessions)"),
    (S, "norm.ppf(1 - 1 / (tried * e))", "norm.ppf(1 - 1 / tried)"),
    (S, "if tried < 2:", "if tried < 1:"),
    (S, "((outside == picked).sum(1) + 1) / 2", "1"),
    (S, "place / (tried + 1) <= 0.5", "place / tried <= 0.5"),
    (S, "excess[len(excess) - blocks * size :]", "excess[: blocks * size]"),
    (S, "ratios(chosen).argmax(1)", "ratios(chosen).argmin(1)"),
    # report
    (P, "for each in gone if first < each.row <= last", "for each in gone if first < each.row"),
    (P, "for each in gone if first < each.row <= last", "for each in gone if first <= each.row <= last"),
    (P, "Departure(each.row - first,", "Departure(each.row - first + 1,"),
    (P, '"unexplained": case.unexplained', '"unexplained": case.bankrupt'),
    (P, "1 - lost[each.reason]", "lost[each.reason]"),
    (P, "held = held & each.known", "held = held"),
    (P, "if method is not None and shapes[k][0] is not None]", "if shapes[k][0] is not None]"),
    (P, "against = [_luck([shapes[k][c] for k in tried])", "against = [_luck([shapes[k][0] for k in tried])"),
    (P, "np.std(ratios, ddof=1)", "np.std(ratios)"),
    (P, "np.log1p(total / after)", "total / after"),
    (P, "np.log1p(ledger.gains[1:] / before)", "ledger.gains[1:] / before"),
    (P, "- 1 - interest(self.assumptions, self.sessions)[1:]", "- 1"),
    (P, "if held[dates < first + each.row, each.column].any()", "if True"),
    (P, "against[0] * sqrt(YEAR) if len(tried) > 1", "against[0] if len(tried) > 1"),
    (P, "None if method is None else against[c]", "against[c]"),
    (P, "if left(0) <= 0:", "if left(1) <= 0:"),
    # text
    (T, "if len(nets) == len(priced) else None", "if nets else None"),
    (T, "(each.case.bankrupt, each.case.unexplained) == lost", "True"),
    (T, "other.growth.net - main.growth.net", "main.growth.net - other.growth.net"),
    # command
    (O, 'if span == "test" and space.permit() is None:', 'if span == "test" and space.permit() is not None:'),
    (O, "NEAR: Final = 31", "NEAR: Final = 30"),
    (O, "NEAR: Final = 31", "NEAR: Final = 32"),
    (O, 'pl.col("valid_to").is_not_null() & ', ""),
    (O, "maintain_order=True).last()", "maintain_order=True).first()"),
    (O, "known = instant(panel.closes[-1])", "known = instant(panel.closes[-1] + np.timedelta64(60, "D"))"),
    (O, 'reason = "bankrupt" if "1.03" in items else "bought" if "2.01" in items', 'reason = "bought" if "2.01" in items else "bankrupt" if "1.03" in items'),
    (O, "int(priced[-1]) + 1, column", "int(priced[-1]), column"),
    (O, "or priced[-1] == len(panel.sessions) - 1", ""),
    (O, "HISTORY[span] if part.only is None else (span,)", "(span,)"),
    (O, "windows[-1].last", "windows[0].last"),
    (O, "for name in WINDOWS[span]], axis=0)", "for name in WINDOWS[span][:1]], axis=0)"),
]


def main() -> int:
    survivors, start = [], time.perf_counter()
    for number, (name, old, new) in enumerate(MUTANTS):
        file = ROOT / name
        text = file.read_text()
        if text.count(old) != 1:
            print(f"{number:3} NOT FOUND ({text.count(old)}) {name}: {old}", flush=True)
            survivors.append(number)
            continue
        file.write_text(text.replace(old, new))
        try:
            order = ["pytest", "tests/portfolio", "-x", "-q", "-n", "4", "-p", "no:cacheprovider", "--no-header"]
            done = subprocess.run(["uv", "run", "--no-sync", *order], capture_output=True, text=True)
        finally:
            file.write_text(text)
        failed = [line for line in done.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
        verdict = "killed  " if done.returncode == 1 and failed else "SURVIVED" if done.returncode == 0 else f"exit {done.returncode}"
        if verdict != "killed  ":
            survivors.append(number)
        print(f"{number:3} {verdict} {name}: {old[:70]!r} -> {new[:50]!r} | {failed[0][:110] if failed else ''}", flush=True)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} killed in {time.perf_counter() - start:.0f} s; left: {survivors}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
