"""The timetable of the New York exchange."""

from datetime import date

import numpy as np

from quantlab import sessions


def test_the_day_after_thanksgiving_closes_at_one() -> None:
    days, closes = sessions.between(date(2026, 11, 25), date(2026, 11, 30))
    assert days.astype(str).tolist() == ["2026-11-25", "2026-11-27", "2026-11-30"]
    assert closes.astype("datetime64[h]").astype(str).tolist() == ["2026-11-25T21", "2026-11-27T18", "2026-11-30T21"]
    assert sessions.half(days).tolist() == [False, True, False]


def test_the_hour_of_a_close_follows_the_clocks_of_new_york() -> None:
    days, closes = sessions.between(date(2026, 3, 6), date(2026, 3, 9))  # they change on the Sunday between both
    assert (closes - days).astype("timedelta64[h]").astype(np.int64).tolist() == [21, 20]
