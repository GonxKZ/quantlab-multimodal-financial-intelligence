"""Sessions of the New York exchange, the instant when each one closes, and the ones that were expected."""

from datetime import UTC, date, datetime
from functools import lru_cache

import exchange_calendars
import numpy as np

from quantlab.contracts.panel import Days, Mask, Rows

FIRST, LAST = date(2000, 1, 3), date(2027, 12, 31)


def instant(value: np.datetime64) -> datetime:
    """The same moment for the tables, which speak in dates of Python with their zone."""
    moment: datetime = value.astype("datetime64[us]").item()
    return moment.replace(tzinfo=UTC)


@lru_cache(maxsize=1)
def _calendar() -> tuple[Days, Days, Days, Days]:
    calendar = exchange_calendars.get_calendar("XNYS", start=FIRST.isoformat(), end=LAST.isoformat())
    days = np.asarray(calendar.sessions.values, dtype="datetime64[D]")
    closes = np.asarray(calendar.closes.dt.tz_convert(None).values, dtype="datetime64[us]")
    # a hurricane and four state funerals closed the exchange with little or no notice: nobody expected those days
    sudden = np.asarray([day.date() for day in calendar.adhoc_holidays], dtype="datetime64[D]")
    inside = (sudden > days[0]) & (sudden < days[-1])
    early = np.asarray(calendar.early_closes.values, dtype="datetime64[D]")
    return days, closes, np.union1d(days, sudden[inside]), early


def between(first: date, last: date) -> tuple[Days, Days]:
    """Sessions from `first` to `last`, both included, with their closes in UTC."""
    if first < FIRST or last > LAST:
        raise ValueError(f"the calendar goes from {FIRST} to {LAST}, not from {first} to {last}")
    days, closes, _, _ = _calendar()
    inside = (days >= np.datetime64(first)) & (days <= np.datetime64(last))
    return days[inside], closes[inside]


def expected(origins: Days, steps: int) -> Days:
    """[O, steps] the sessions that the timetable announced at each origin, before any sudden closure."""
    announced = _calendar()[2]
    start: Rows = np.searchsorted(announced, origins, side="right").astype(np.int64)
    return announced[start[:, None] + np.arange(steps)]


def half(days: Days) -> Mask:
    """Whether the exchange closes at 13:00 on each day. It is announced years in advance."""
    return np.isin(days, _calendar()[3])
