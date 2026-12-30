"""The detector bets against the calibration of a model: it stays quiet while there is nothing to see."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import beta, norm

from quantlab.contracts.forecasts import DECILES, LEVELS
from quantlab.monitoring.calibration import SHAPES, Detector, payoffs, places
from quantlab.monitoring.simulation import delays

YEAR = 252


@pytest.mark.parametrize("levels", [LEVELS, DECILES, (0.5,)])
def test_no_bet_wins_anything_against_a_calibrated_model(levels: tuple[float, ...]) -> None:
    chances = np.diff([0.0, *levels, 1.0])
    pays = payoffs(levels)
    assert pays.shape == (len(levels) + 1, 9)
    np.testing.assert_allclose(chances @ pays, 1, rtol=1e-12)


def test_a_bet_pays_the_mean_of_its_density_in_the_bin() -> None:
    edges = [0.0, *LEVELS, 1.0]
    for bet, (a, b) in enumerate(SHAPES):
        for k in (0, 3, 15):
            low, high = edges[k], edges[k + 1]
            area, _ = quad(lambda u, a=a, b=b: float(beta.pdf(u, a, b)), low, high)
            assert payoffs(LEVELS)[k, bet] == pytest.approx(area / (high - low), rel=1e-6)


def test_an_outcome_falls_between_two_quantiles() -> None:
    quantiles = np.asarray([[-1.0, 0.0, 1.0]] * 6 + [[-1.0, np.nan, 1.0]], np.float32)
    outcomes = np.asarray([-2.0, -1.0, -0.5, 0.5, 7.0, np.nan, 0.5])
    # the chance of a quantile includes the quantile itself
    assert places(outcomes, quantiles).tolist() == [0, 0, 1, 2, 3, -1, -1]


def test_the_value_follows_the_formula_one_detector_for_each_remainder() -> None:
    """Written again as it is in the paper, with a list for each bet and remainder of the session."""
    rng, horizon, assets = np.random.default_rng(3), 5, 4
    fell = rng.integers(-1, len(LEVELS) + 1, size=(40, assets))
    fell[7] = -1  # a session without any outcome
    detector, pays = Detector(horizon, assets), payoffs(LEVELS)
    together = [[0.0] * 9 for _ in range(horizon)]
    apart = [[[0.0] * 9 for _ in range(horizon)] for _ in range(assets)]
    for t, row in enumerate(fell):
        detector.see(row)
        seen = [n for n in range(assets) if row[n] >= 0]
        for bet in range(9):
            if seen:
                stake = sum(pays[row[n], bet] for n in seen) / len(seen)
                together[t % horizon][bet] = stake * (together[t % horizon][bet] + 1)
            for n in seen:
                apart[n][t % horizon][bet] = pays[row[n], bet] * (apart[n][t % horizon][bet] + 1)
        assert detector.value == pytest.approx(max(sum(m) / 9 for m in together))
        assert detector.alone.tolist() == pytest.approx([max(sum(m) / 9 for m in one) for one in apart])


@pytest.mark.parametrize(
    ("width", "shift", "fault"),
    [(0.6, 0.0, "narrow"), (1.7, 0.0, "wide"), (1.0, 0.5, "above"), (1.0, -0.5, "below")],
)
def test_it_says_in_which_way_the_model_fails(width: float, shift: float, fault: str) -> None:
    rng = np.random.default_rng(5)
    detector = Detector(1, 30)
    quantiles = np.tile(width * norm.ppf(LEVELS), (30, 1)).astype(np.float32)
    for _ in range(200):
        detector.see(places(rng.standard_normal(30) + shift, quantiles))
    assert detector.value > 1000
    assert fault in detector.fault


def test_a_perfect_model_seldom_raises_an_alarm_in_a_year() -> None:
    """The bound is t / c = 25 %; the research measured 12 and 13 % with nine deciles and 103 levels."""
    waits = delays((1,), 1000, series=500, sessions=YEAR, seed=0)
    assert np.isfinite(waits).mean() < 0.25


def test_a_volatility_30_per_cent_short_is_seen_in_sixty_sessions() -> None:
    waits = delays((1,), 1000, series=500, sessions=2 * YEAR, seed=1, width=0.7)
    assert np.isfinite(waits).all()
    assert np.median(waits) <= 60


def test_overlapping_horizons_do_not_shout_at_a_perfect_model() -> None:
    """Taken as if they were independent, the outcomes at five sessions gave an alarm in 99 % of the series."""
    waits = delays((5,), 1000, series=500, sessions=YEAR, seed=2)
    assert np.isfinite(waits).mean() < 0.25
