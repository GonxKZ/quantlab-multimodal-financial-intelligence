"""The experiment files: names that exist, the cost that was planned, and one place where a setting is chosen."""

from pathlib import Path

import pytest

from quantlab import discovery, models, sessions
from quantlab.config import ExperimentConfig, Protocol, SearchConfig, expand, read

CONFIGS = Path(__file__).parents[2] / "configs"
EXPERIMENTS = {file.stem: read(file, ExperimentConfig) for file in (CONFIGS / "experiments/trees").glob("*.toml")}
SEARCHES = {file.stem: read(file, SearchConfig) for file in (CONFIGS / "search/trees").glob("*.toml")}
LIBRARIES = {name.removeprefix("trees.") for name in discovery.names("quantlab.models") if name.startswith("trees.")}


def test_every_library_has_its_experiment_and_its_search() -> None:
    assert SEARCHES.keys() == LIBRARIES
    assert EXPERIMENTS.keys() >= LIBRARIES


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_an_experiment_can_be_run(name: str) -> None:
    experiment = EXPERIMENTS[name]
    assert set(experiment.data.features) <= set(discovery.names("quantlab.features"))
    settings = models.settle(experiment.model).params
    kind = str(settings["target"])
    assert name == experiment.model.name.removeprefix("trees.") + {"variance": "", "return": "_return"}.get(
        kind, "_tail"
    )


@pytest.mark.parametrize("name", [name for name in EXPERIMENTS if name not in LIBRARIES])
def test_a_tail_and_a_return_use_what_was_chosen_for_the_variance(name: str) -> None:
    """Only the variance has a search. Whoever changes its settings changes them here too, or this fails."""
    experiment = EXPERIMENTS[name]
    chosen = EXPERIMENTS[experiment.model.name.removeprefix("trees.")]
    own = {"target", "horizons"} | ({"trees"} if name == "lightgbm_tail" else set())
    here, there = (models.settle(one.model).params for one in (experiment, chosen))
    assert {key: value for key, value in here.items() if key not in own} == {
        key: value for key, value in there.items() if key not in own
    }
    assert experiment.data == chosen.data
    assert experiment.refit == chosen.refit


@pytest.mark.parametrize("name", SEARCHES)
def test_a_search_costs_what_was_planned(name: str) -> None:
    """Six settings, one seed and one fit for each validation: the budget has no room for more."""
    search, protocol = SEARCHES[name], read(CONFIGS / "protocol.toml", Protocol)
    assert search.trials == 6
    assert search.base.data == EXPERIMENTS[name].data
    for trial in expand(search):
        assert models.settle(trial.model).params["target"] == "variance"
        assert trial.seeds == {}
    for window in (protocol.scored["A"], protocol.scored["B"]):
        assert len(sessions.between(window.first, window.last)[0]) <= search.base.refit.every
