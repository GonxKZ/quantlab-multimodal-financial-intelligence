"""What every network owes to the loop, and what each one promises about its inputs."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from quantlab import discovery, models
from quantlab.config import ExperimentConfig, SearchConfig, expand, read
from quantlab.contracts.models import FitReport, FitWindow, Runtime, Strict
from quantlab.contracts.panel import HORIZONS, Compact, Panel, Rows, future_variance
from quantlab.evaluation.losses import qlike
from quantlab.models.neural.tcn import Tcn
from quantlab.models.reference import ewma
from quantlab.training import inputs
from quantlab.training.forecaster import NeuralForecaster
from quantlab.training.interfaces import Batch
from quantlab.training.losses import LOSSES

CONFIGS = Path(__file__).parents[2] / "configs"
NAMES = discovery.names("quantlab.models.neural")
WINDOW, LATER = FitWindow(0, 499), np.arange(500, 600)
LEARNING = {"epochs": 12, "learning_rate": 0.02}


def built(
    name: str, training: Mapping[str, object], network: Mapping[str, object] | None = None, **settings: object
) -> NeuralForecaster[Strict]:
    """The smallest version of a network, with some settings changed."""
    spec = models.get(f"neural.{name}")
    usual = spec.smoke.model_dump()
    changed = {"network": usual["network"] | dict(network or {}), "training": usual["training"] | dict(training)}
    return cast("NeuralForecaster[Strict]", spec.build(changed | settings, Runtime()))


def fitted(model: NeuralForecaster[Strict], panel: Panel) -> FitReport:
    return model.fit(panel.until(WINDOW.last), WINDOW, HORIZONS, seed=0)


def said(model: NeuralForecaster[Strict] | ewma.Ewma, panel: Panel, origins: Rows = LATER) -> Compact:
    variance = model.predict(panel.until(int(origins[-1])), origins).variance
    assert variance is not None
    return variance


def averaged(panel: Panel) -> Compact:
    model = ewma.Ewma(ewma.Params(), Runtime())
    model.fit(panel, WINDOW, HORIZONS, seed=0)
    return said(model, panel)


def scored(variance: Compact, panel: Panel) -> NDArray[np.float64]:
    """Mean QLIKE at each horizon of the members with an outcome."""
    seen = np.stack([future_variance(panel, h).value[LATER] for h in HORIZONS], -1)
    use = panel.members[LATER] & np.isfinite(seen).all(-1)
    return qlike(seen[use], variance[use].astype(np.float64)).mean(0)


def everybody(model: NeuralForecaster[Strict], panel: Panel, origin: int) -> Batch:
    """The section of one origin, as the network reads it."""
    panel = inputs.with_own(panel.until(origin))
    path, there = inputs.corrected(panel, model.params.offset), np.zeros_like(panel.members)
    there[origin] = panel.members[origin]
    rows, columns = inputs.arrange(there, sections=True)
    places = inputs.Places.at(rows, columns, there, there, model.device)
    return model.reading.load(panel, path, model.params.training.context, model.device).batch(places, sections=True)


def test_there_are_eight_networks_and_their_control() -> None:
    assert set(NAMES) == {"gru", "itransformer", "linear", "lstm", "nbeats", "nhits", "patchtst", "tcn", "tft"}


@pytest.mark.parametrize("name", NAMES)
def test_a_network_that_has_not_learned_says_what_it_corrects(name: str, planted: Panel) -> None:
    model = built(name, {"epochs": 0})
    fitted(model, planted)
    with torch.no_grad():
        correction, state = model.network(everybody(model, planted, 500))
    assert not correction.any()
    assert state.shape[1] == model.network.width
    np.testing.assert_allclose(said(model, planted), averaged(planted), rtol=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_a_network_finds_a_signal_that_an_average_cannot_see(name: str, planted: Panel) -> None:
    model = built(name, LEARNING)
    fitted(model, planted)
    ours, average = scored(said(model, planted), planted), scored(averaged(planted), planted)
    assert (ours < average).all()
    assert (average - ours)[0] > 0.3  # tomorrow is where it shows: the average is wrong by a factor of four


@pytest.mark.parametrize("name", NAMES)
def test_a_network_that_can_stop_leaves_the_noise_alone(name: str, noise: Panel) -> None:
    free, careful = (built(name, LEARNING | given, offset="base") for given in ({}, {"patience": 2}))
    moved = list[float]()
    for model in (free, careful):
        fitted(model, noise)
        there = noise.members[LATER]
        ratio = np.log(said(model, noise)[there] / (1e-4 * np.asarray(HORIZONS)))
        moved.append(float(np.sqrt((ratio**2).mean())))
    assert moved[1] < 0.1
    assert moved[1] < moved[0]


@pytest.mark.parametrize("name", NAMES)
def test_the_same_seed_gives_the_same_weights(name: str, planted: Panel) -> None:
    drawn = {"dropout": 0.2} if "dropout" in type(built(name, {}).params.network).model_fields else {}
    weights = list[dict[str, torch.Tensor]]()
    for seed in (0, 0, 1):
        model = built(name, {}, network=drawn)
        model.fit(planted.until(300), FitWindow(0, 300), HORIZONS, seed)
        weights.append(model.parts.state_dict())
    one, same, other = weights
    assert all(torch.equal(one[key], same[key]) for key in one)
    assert not all(torch.equal(one[key], other[key]) for key in one)


@pytest.mark.parametrize("loss", LOSSES)
def test_every_loss_learns_the_same_signal(loss: str, planted: Panel) -> None:
    model = built("gru", LEARNING | {"loss": loss})
    fitted(model, planted)
    ours, average = scored(said(model, planted), planted), scored(averaged(planted), planted)
    assert ours[0] < average[0] - 0.3


def test_a_convolution_never_looks_ahead(planted: Panel) -> None:
    model = built("tcn", {})
    fitted(model, planted)
    network, history = model.network, everybody(model, planted, 500).history
    assert isinstance(network, Tcn)
    changed = history.clone()
    changed[:, 12:] += 1
    with torch.no_grad():
        before, after = network.states(history), network.states(changed)
    torch.testing.assert_close(before[:, :12], after[:, :12], rtol=0, atol=0)
    assert (before[:, 12:] != after[:, 12:]).any(-1).all()
    earliest = history.clone()
    earliest[:, 0] += 1
    with torch.no_grad():
        assert (network.states(earliest)[:, -1] != before[:, -1]).any()  # and the last state reaches the whole context


def test_the_order_of_the_assets_does_not_matter_and_a_gap_tells_nobody_anything(planted: Panel) -> None:
    model = built("itransformer", LEARNING)
    fitted(model, planted)
    batch = everybody(model, planted, 500)
    assert batch.assets_per_origin is not None
    order = torch.randperm(batch.assets_per_origin, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        usual, _ = model.network(batch)
        turned, _ = model.network(replace(batch, history=batch.history[order], present=batch.present[order]))
        torch.testing.assert_close(turned, usual[order], rtol=1e-5, atol=1e-6)
        absent = batch.present.clone()
        absent[2] = False
        history = batch.history.clone()
        history[2] = 1e3
        one, _ = model.network(replace(batch, present=absent))
        two, _ = model.network(replace(batch, present=absent, history=history))
    others = torch.arange(len(usual)) != 2
    torch.testing.assert_close(one[others], two[others], rtol=0, atol=0)
    assert not torch.allclose(one[others], usual[others], atol=1e-4)  # when it was there, the others did read it


@pytest.mark.parametrize("name", ["nbeats", "nhits"])
def test_the_networks_of_blocks_only_read_the_variance(name: str, planted: Panel) -> None:
    model = built(name, LEARNING)
    fitted(model, planted)
    batch = everybody(model, planted, 500)
    returns, variance = batch.history.clone(), batch.history.clone()
    returns[..., 2] += 1
    variance[..., 1] += 1
    with torch.no_grad():
        usual, other, moved = (model.network(replace(batch, history=h))[0] for h in (batch.history, returns, variance))
    assert torch.equal(usual, other)
    assert not torch.equal(usual, moved)


@pytest.mark.parametrize(("name", "network"), [("tft", {}), ("linear", {"calendar": True})])
def test_the_timetable_and_the_slow_variables_are_read(name: str, network: dict[str, object], noise: Panel) -> None:
    """The variance of a Friday is known in advance, and a slow variable tells the level of the next weeks."""
    rng = np.random.default_rng(1)
    level = np.repeat(rng.choice([-0.7, 0.7], 40), 20)[: len(noise.sessions), None]
    friday = (noise.sessions.astype(np.int64) + 3) % 7 == 4
    variance = noise.variance * np.exp(np.vstack([level[:1], level[:-1]])) * np.where(friday, 4.0, 1.0)[:, None]
    slow = np.broadcast_to(level, variance.shape).astype(np.float32)
    panel = replace(noise, variance=variance, features={**noise.features, "macro.made/value": slow})
    gains = list[NDArray[np.float64]]()
    for given in ({}, {"slow": {"macro": ["macro."]}}):
        model = built(name, LEARNING, network, offset="base", **given)
        fitted(model, panel)
        gains.append(scored(said(model, panel), panel))
        fridays = friday[LATER + 1]
        days = said(model, panel)[..., 0]
        assert np.nanmedian(days[fridays]) > 1.5 * np.nanmedian(days[~fridays])
    without, with_level = gains
    assert (with_level < without - 0.03).all()


@pytest.mark.parametrize("folder", ["experiments", "search"])
def test_every_experiment_builds_its_network(folder: str) -> None:
    files = sorted((CONFIGS / folder / "neural").glob("*.toml"))
    assert {file.stem for file in files} >= set(NAMES)
    for file in files:
        search = read(file, SearchConfig) if folder == "search" else None
        for experiment in expand(search) if search else [read(file, ExperimentConfig)]:
            models.get(experiment.model.name).build(models.settle(experiment.model).params, Runtime())
            assert (experiment.refit.window, experiment.refit.every) == ("expanding", 504)


def test_a_search_starts_from_the_experiment_and_tries_the_same_rates() -> None:
    rates = set[str]()
    for file in sorted((CONFIGS / "search" / "neural").glob("*.toml")):
        search = read(file, SearchConfig)
        assert search.base == read(CONFIGS / "experiments" / "neural" / file.name, ExperimentConfig)
        assert (search.trials, search.whole) == (6, False)
        rates.add(str(search.space["training.learning_rate"]))
    assert len(rates) == 1
