"""Averages that only look back, against the same sums done one by one."""

import numpy as np
import pytest

from quantlab.rolling import smooth, trailing


def test_a_mean_counts_today_and_only_the_days_with_a_value() -> None:
    rng = np.random.default_rng(0)
    daily = np.where(rng.random((80, 3)) < 0.15, np.nan, rng.normal(size=(80, 3)))
    means = trailing(daily, 10)
    for t, n in np.ndindex(daily.shape):
        window = daily[max(t - 9, 0) : t + 1, n]
        seen = window[np.isfinite(window)]
        expected = seen.mean() if t >= 9 and len(seen) >= 8 else np.nan
        assert means[t, n] == pytest.approx(expected, nan_ok=True)
    assert 0 < np.isnan(means[9:]).sum() < means[9:].size
    assert np.isnan(trailing(daily[:9], 10)).all()


def test_a_level_starts_at_the_first_price_and_waits_across_a_gap() -> None:
    daily = np.array([[np.nan], [4.0], [np.nan], [8.0]])
    np.testing.assert_allclose(smooth(daily, 0.75)[:, 0], [np.nan, 4.0, 4.0, 5.0])
