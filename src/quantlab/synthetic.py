"""An invented market with known parameters, for tests, the demo and the continuous integration.

It repeats the traps of the real data: a dividend, another one on the eve of a split, a company that goes bankrupt, a
symbol that a second company uses later, a company that joins the universe long after its first price, a macro figure
that is corrected, notices and accounts sent after the close, and a debt that is told again a year later with another
number.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
from numpy.typing import NDArray

from quantlab import sessions
from quantlab.contracts.tables import TABLES, MemoryTables, Table, TimeBasis

NEW_YORK = ZoneInfo("America/New_York")
STEPS = 78  # five-minute moves inside a session; between two of them the price is not seen, as in the market
ENCODERS = (date(2013, 12, 31), date(2014, 12, 31))  # last day of the text that each invented encoder read


@dataclass(frozen=True, slots=True)
class World:
    tables: MemoryTables
    names: tuple[str, ...]  # [N] identifier of each column of the truth
    daily_variance: NDArray[np.float64]  # [T, N] the true one, which no model may read
    returns: NDArray[np.float64]  # [T, N] the true log returns, also of who does not trade


def invent(first: date, last: date, stocks: int = 10, places: int = 7, seed: int = 0) -> World:
    """Two funds and `stocks` companies whose variance follows a common GARCH process and one of their own.

    Each quarter the `places` most traded companies form the universe. The last one trades little at first and more
    than anyone in the end.
    """
    rng = np.random.default_rng(seed)
    days, closes = sessions.between(first, last)
    length, width = len(days), stocks + 2
    names = ["ETF0", "ETF1", *(f"S{n:03d}" for n in range(stocks))]
    truth = np.empty((length, width))
    variance, shock = np.full(width, 1.5e-4), np.zeros(width)
    moves = np.empty((length, width, STEPS + 1))
    for t in range(length):
        variance = 6e-6 + 0.08 * shock**2 + 0.88 * variance
        truth[t] = variance
        common, own = rng.standard_normal((1, STEPS + 1)), rng.standard_normal((width, STEPS + 1))
        weight = np.sqrt(np.r_[0.25, np.full(STEPS, 0.75 / STEPS)])  # a quarter of the variance comes overnight
        moves[t] = np.sqrt(variance)[:, None] * weight * (np.sqrt(0.3) * common + np.sqrt(0.7) * own)
        shock = moves[t].sum(1)
    path = moves.reshape(length, width, -1)
    overnight, inside = path[..., 0], path[..., 1:].cumsum(-1)
    log_close = np.log(50.0) + np.cumsum(overnight + inside[..., -1], 0)
    log_open = log_close - inside[..., -1]
    top, low = np.maximum(inside.max(-1), 0), np.minimum(inside.min(-1), 0)
    prices = {
        "open": np.exp(log_open),
        "high": np.exp(log_open + top),
        "low": np.exp(log_open + low),
        "close": np.exp(log_close),
    }
    volume = np.exp(rng.normal(np.linspace(14.0, 12.0, width), 0.3, (length, width)))
    volume[:, -1] *= np.exp(np.linspace(-2.0, 4.0, length))
    paid, split, gone = length // 3, length // 2, 3 * length // 4
    cash = 0.01 * prices["open"][[paid, split - 1], [3, 2]]
    for values in prices.values():
        values[paid:, 3] *= 0.99  # S001 pays one per cent of its price
        values[split - 1 :, 2] *= 0.99  # so does S000, which splits four for one on the next day
        values[split:, 2] /= 4
    volume[split:, 2] *= 4
    alive = np.ones((length, width), np.bool_)
    alive[gone:, 4] = False  # S002 stops trading, and S003 takes its symbol a month later
    alive[: gone + 21, 5] = False
    rows, columns = np.nonzero(alive)
    bars = pl.DataFrame(
        {
            "asset_id": np.asarray(names)[columns],
            "session": days[rows],
            **{name: values[rows, columns] for name, values in prices.items()},
            "volume": volume[rows, columns],
            "quality": np.zeros(len(rows), np.uint16),
        }
    ).with_columns(*_at(closes[rows]), *_origin(TimeBasis.SESSION_CLOSE))
    happens = np.asarray([paid, split - 1, split], np.int64)
    actions = pl.DataFrame(
        {
            "asset_id": ["S001", "S000", "S000"],
            "ex_date": days[happens],
            "kind": ["dividend", "dividend", "split"],
            "factor": [1.0, 1.0, 0.25],
            "cash": [*cash, 0.0],
            "confirmed": [True] * 3,
        }
    ).with_columns(*_at(closes[happens - 1]), *_origin(TimeBasis.SESSION_CLOSE))
    symbols = pl.DataFrame(
        {
            "asset_id": names,
            "cik": [None, None, *range(1000, 1000 + stocks)],
            "symbol": ["SPX", "GLX", "AAA", "BBB", "CCC", "CCC", *(f"D{n}" for n in range(stocks - 4))],
            "valid_from": [days[0].item()] * 5 + [days[gone + 21].item()] + [days[0].item()] * (stocks - 4),
            "valid_to": [None] * 4 + [days[gone - 1].item()] + [None] * (stocks - 3),
            "asset_type": ["etf", "etf", *["stock"] * stocks],
            "evidence": ["invented"] * width,
        }
    )
    tables = {
        Table.DAILY_BAR: _typed(Table.DAILY_BAR, bars),
        Table.CORPORATE_ACTION: _typed(Table.CORPORATE_ACTION, actions),
        Table.ASSET_SYMBOL: _typed(Table.ASSET_SYMBOL, symbols),
        Table.UNIVERSE_MEMBER: _typed(
            Table.UNIVERSE_MEMBER, _members(names, days, prices["close"] * volume, alive, places)
        ),
        Table.MACRO_OBSERVATION: _typed(Table.MACRO_OBSERVATION, _payrolls(first, last, rng)),
        **_texts(days, alive, symbols["symbol"].to_list(), rng),
        **_accounts(days, alive, symbols["symbol"].to_list(), rng),
    }
    return World(MemoryTables(tables, f"synthetic-{seed}"), tuple(names), truth, moves.sum(-1))


def _members(
    names: list[str], days: NDArray[np.datetime64], traded: NDArray[np.float64], alive: NDArray[np.bool_], places: int
) -> pl.DataFrame:
    """The first `places` companies of each quarter by the median traded value of the last 63 sessions."""
    quarter = days.astype("datetime64[M]").astype(np.int64) // 3
    starts = [0, *(np.flatnonzero(np.diff(quarter)) + 1).tolist()]
    rows: list[tuple[date, str, int, float, date, date | None]] = []
    for start, end in zip(starts, [*starts[1:], len(days)], strict=True):
        present = [n for n in range(2, len(names)) if alive[max(start - 1, 0), n]]
        value = {n: float(np.median(traded[max(start - 63, 0) : start + 1, n])) for n in present}
        for place, n in enumerate(sorted(present, key=lambda n: -value[n])[:places], start=1):
            last = int(np.flatnonzero(alive[:end, n])[-1])
            rows.append((days[start].item(), names[n], place, value[n], days[start].item(), days[last].item()))
    schema = TABLES[Table.UNIVERSE_MEMBER].columns
    return pl.DataFrame(rows, schema=dict(schema), orient="row")


def _payrolls(first: date, last: date, rng: np.random.Generator) -> pl.DataFrame:
    """A monthly figure published on the 5th at 08:30 in New York, together with the correction of the month before."""
    rows: list[tuple[str, float, datetime, datetime]] = []
    month, previous = date(first.year, first.month, 1), None
    while month <= last:
        end = datetime.combine((month + timedelta(days=32)).replace(day=1) - timedelta(days=1), time(), UTC)
        out = datetime.combine((month + timedelta(days=32)).replace(day=5), time(8, 30), NEW_YORK).astimezone(UTC)
        value = float(rng.normal(150, 60))
        rows.append(("rtdsm/payrolls", value, end, out))
        if previous:
            rows.append(("rtdsm/payrolls", previous[0] + float(rng.normal(0, 40)), previous[1], out))
        previous, month = (value, end), (month + timedelta(days=32)).replace(day=1)
    frame = pl.DataFrame(rows, schema=["series_id", "value", "event_at", "available_at"], orient="row")
    return frame.with_columns(pl.col("available_at").alias("published_at"), *_origin(TimeBasis.OFFICIAL_SCHEDULE))


def _texts(
    days: NDArray[np.datetime64], alive: NDArray[np.bool_], symbols: Sequence[str], rng: np.random.Generator
) -> dict[Table, pl.DataFrame]:
    """A notice of results per company and quarter, at 17:45 in New York, and a headline a week later, at 10:00.

    S002 files for bankruptcy two sessions before it stops trading. A headline names a symbol, not a company.
    """
    notices: list[tuple[str, str, int, datetime]] = []
    documents: list[tuple[str, int | None, str | None, str, str | None, str, datetime]] = []

    def at(row: int, clock: time) -> datetime:
        return datetime.combine(days[row].item(), clock, NEW_YORK).astimezone(UTC)

    def tell(n: int, row: int, item: str, words: str) -> None:
        cik, accession = 1000 + n - 2, f"{1000 + n - 2:010d}-{row:06d}"
        notices.append((accession, item, cik, at(row, time(17, 45))))
        for text, kind, when in (
            (words, "filing", at(row, time(17, 45))),
            (f"{symbols[n]}: {words}", "headline", None),
        ):
            code = hashlib.sha256(text.encode()).hexdigest()
            if when is not None:
                documents.append((code, cik, None, kind, accession, text, when))
            elif row + 5 < len(days) and alive[row + 5, n]:
                documents.append((code, None, symbols[n], kind, None, text, at(row + 5, time(10))))

    for n in range(2, alive.shape[1]):
        trading = np.flatnonzero(alive[:, n])
        for row in range(int(trading[0]) + int(rng.integers(40)), int(trading[-1]), 63):
            tell(n, row, "2.02", f"company {n} reports the results of period {row}")
    gone = int(np.flatnonzero(alive[:, 4])[-1])
    tell(4, gone - 2, "1.03", "company 4 files for bankruptcy")
    events = pl.DataFrame(notices, schema=["accession", "item", "cik", "available_at"], orient="row")
    texts = pl.DataFrame(
        documents,
        schema=dict(TABLES[Table.DOCUMENT].columns) | {"available_at": pl.Datetime("us", "UTC")},
        orient="row",
    )
    codes = texts["document_id"].unique(maintain_order=True)
    vectors = [
        pl.DataFrame(
            {
                "document_id": codes,
                "encoder": f"invented-{cutoff.year}",
                "encoder_cutoff": cutoff,
                "max_tokens": 256,
                "vector": rng.standard_normal((len(codes), 8)).tolist(),
            }
        )
        for cutoff in ENCODERS
    ]
    when = [pl.col("available_at").alias("event_at"), pl.col("available_at").alias("published_at")]
    events = events.with_columns(pl.lit("after_close").alias("market_session"), *when)
    return {
        Table.FILING_EVENT: _typed(Table.FILING_EVENT, events.with_columns(_origin(TimeBasis.EDGAR_ACCEPTED))),
        Table.DOCUMENT: _typed(Table.DOCUMENT, texts.with_columns(*when, *_origin(TimeBasis.EDGAR_ACCEPTED))),
        Table.TEXT_VECTOR: _typed(Table.TEXT_VECTOR, pl.concat(vectors)),
    }


def _accounts(
    days: NDArray[np.datetime64], alive: NDArray[np.bool_], symbols: Sequence[str], rng: np.random.Generator
) -> dict[Table, pl.DataFrame]:
    """A report per company and quarter, sent at 17:45 in New York: too late for that day, so it is out the next one."""
    reports: list[tuple[str, int, str, int, str, str, date, datetime, datetime]] = []
    facts: list[tuple[int, str, datetime, datetime, str, date, int, float]] = []
    years = range(days[0].item().year - 2, days[-1].item().year + 1)  # each report also speaks of a year before
    ends = [date(year, month, day) for year in years for month, day in ((3, 31), (6, 30), (9, 30), (12, 31))]
    for n in range(2, alive.shape[1]):
        cik, books, waits = 1000 + n - 2, _books(ends, rng, corrects=n == 3), rng.integers(10, size=len(ends))
        for q in range(8, len(ends)):
            form, wait = ("10-K", 55) if q % 4 == 3 else ("10-Q", 35)
            row = int(np.searchsorted(days, np.datetime64(ends[q] + timedelta(days=wait + int(waits[q])))))
            if row + 1 < len(days) and alive[row, n]:
                accession = f"{cik:010d}-{ends[q]:%y-%m}"
                sent = datetime.combine(days[row].item(), time(17, 45), NEW_YORK).astimezone(UTC)
                known = datetime.combine(days[row + 1].item(), time(9, 30), NEW_YORK).astimezone(UTC)
                reports.append((accession, cik, form, 7372, f"Company {n - 2}", symbols[n], ends[q], sent, known))
                facts += [(cik, accession, sent, known, *figure) for figure in books[q]]
    index = [*TABLES[Table.FILING_INDEX].columns, "published_at", "available_at"]
    figure = ["cik", "accession", "published_at", "available_at", "tag", "period_end", "quarters", "value"]
    frames = {
        Table.FILING_INDEX: pl.DataFrame(reports, schema=index, orient="row"),
        Table.FUNDAMENTAL_FACT: pl.DataFrame(facts, schema=figure, orient="row").with_columns(unit=pl.lit("USD")),
    }
    ended = pl.col("period_end").cast(pl.Datetime("us", "UTC")).alias("event_at")
    origin = _origin(TimeBasis.EDGAR_NEXT_BUSINESS_DAY)
    guessed = pl.lit(value=True).alias("is_estimated")  # nobody publishes the hour, only the day
    return {
        name: _typed(name, frame.with_columns(ended, *origin).with_columns(guessed)) for name, frame in frames.items()
    }


def _books(
    ends: Sequence[date], rng: np.random.Generator, *, corrects: bool
) -> list[list[tuple[str, date, int, float]]]:
    """What the report of each quarter says: tag, end of the period, quarters in it and dollars.

    The balance goes next to the one that closed the year before, and who `corrects` changes the debt that it told then.
    The flows go next to those of a year before, and a 10-K gives the whole year and not its last quarter.
    """
    assets = rng.lognormal(21, 1) * np.exp(np.cumsum(rng.normal(0.01, 0.03, len(ends))))
    debt = assets * np.clip(rng.uniform(0.3, 0.7) + np.cumsum(rng.normal(0, 0.01, len(ends))), 0.1, 0.8)
    sales = assets * rng.uniform(0.1, 0.2, len(ends))
    gain = sales * rng.normal(0.08, 0.05, len(ends))
    told: list[list[tuple[str, date, int, float]]] = []
    for q in range(len(ends)):
        length, closed = 4 if q % 4 == 3 else 1, 4 * (q // 4) - 1
        report: list[tuple[str, date, int, float]] = []
        for k, owed in ((q, debt[q]), (closed, debt[closed] * (1.1 if corrects else 1))):
            balance = {"Assets": assets[k], "Liabilities": owed, "StockholdersEquity": assets[k] - owed}
            report += [(tag, ends[k], 0, float(value)) for tag, value in balance.items()]
        for k in (q, q - 4):
            flows = {"Revenues": sales, "NetIncomeLoss": gain}
            report += [(tag, ends[k], length, float(flow[k - length + 1 : k + 1].sum())) for tag, flow in flows.items()]
        told.append(report)
    return told


def _at(closes: NDArray[np.datetime64]) -> list[pl.Series]:
    return [
        pl.Series(name, closes.astype("datetime64[us]")).dt.replace_time_zone("UTC")
        for name in ("event_at", "published_at", "available_at")
    ]


def _origin(basis: TimeBasis) -> list[pl.Expr]:
    return [
        pl.lit(basis.value).alias("time_basis"),
        pl.lit(value=False).alias("is_estimated"),
        pl.lit("synthetic").alias("source"),
        pl.lit("1").alias("source_version"),
    ]


def _typed(table: Table, frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select(pl.col(name).cast(kind) for name, kind in TABLES[table].schema().items())
