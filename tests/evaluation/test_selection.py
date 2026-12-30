"""The rule that chooses among the trials of a search, on trials whose answer is known."""

import pytest

from quantlab.evaluation.selection import choose

DEFAULT = "default"


def test_the_best_mean_of_both_validations_wins() -> None:
    found = choose(
        {DEFAULT: {"A": 1.0, "B": 1.0}, "one": {"A": 0.97, "B": 0.99}, "two": {"A": 0.96, "B": 0.98}}, DEFAULT
    )
    assert found.chosen == "two"
    assert found.discarded == {}
    assert found.means == pytest.approx({DEFAULT: 1.0, "one": 0.98, "two": 0.97})


def test_who_wins_one_validation_and_fails_in_the_other_is_discarded() -> None:
    """Its mean is the best one by far, and it is 3 % worse than the default settings in the crisis."""
    found = choose(
        {
            DEFAULT: {"A": 0.98, "B": 0.96},
            "brilliant": {"A": 0.98 * 1.03, "B": 0.80},
            "steady": {"A": 0.975, "B": 0.955},
        },
        DEFAULT,
    )
    assert found.chosen == "steady"
    assert found.discarded == {"brilliant": "3.0 % worse than the default settings in A"}


def test_one_per_cent_is_allowed() -> None:
    found = choose({DEFAULT: {"A": 1.0, "B": 1.0}, "one": {"A": 1.0099, "B": 0.9}}, DEFAULT)
    assert found.chosen == "one"


def test_the_default_settings_stay_if_nothing_is_better() -> None:
    found = choose(
        {DEFAULT: {"A": 1.0, "B": 1.0}, "one": {"A": 1.02, "B": 0.9}, "two": {"A": 1.0, "B": 1.001}}, DEFAULT
    )
    assert found.chosen == DEFAULT


def test_a_fusion_is_chosen_with_the_only_validation_that_it_has() -> None:
    found = choose({DEFAULT: {"B": 1.0}, "one": {"B": 0.99}}, DEFAULT)
    assert found.chosen == "one"


def test_who_has_no_score_is_not_chosen() -> None:
    found = choose({DEFAULT: {"A": 1.0, "B": 1.0}, "one": {"A": float("nan"), "B": 0.5}}, DEFAULT)
    assert found.chosen == DEFAULT
    assert found.discarded == {"one": "no score in A"}


def test_every_trial_is_scored_in_the_same_validations() -> None:
    with pytest.raises(ValueError, match="one"):
        choose({DEFAULT: {"A": 1.0, "B": 1.0}, "one": {"B": 0.5}}, DEFAULT)
