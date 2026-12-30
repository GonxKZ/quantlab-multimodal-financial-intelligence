"""What is registered, and who may be the champion: the version that the service answers with."""

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quantlab import models
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.models import Component, ModelSpec
from quantlab.contracts.panel import Panel, Rows
from quantlab.contracts.runs import Method
from quantlab.errors import UserError
from quantlab.experiments import run_all
from quantlab.models.reference.log_har import LogHar
from quantlab.registry.enrol import register
from quantlab.registry.promotion import UnservableError, move
from quantlab.registry.store import AlteredVersionError, Registry
from quantlab.runs import RunStore
from quantlab.workspace import MissingRunError, Workspace

NAME = "volatility"

BORROWED = '''
"""The average of past variances, as if somebody had published it for research only."""

from dataclasses import replace

from quantlab.models.reference import ewma

CARD = ewma.SPEC.card.model_copy(update={"name": "borrowed", "license": "CC-BY-NC-4.0", "servable": False})
SPEC = replace(ewma.SPEC, card=CARD)
'''

EXPERIMENT = """
id = "{name}"
model.name = "{model}"
refit = {{ window = "rolling", every = 252 }}
{more}
"""


@pytest.fixture
def borrowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A model that nobody may serve."""
    (tmp_path / "models").mkdir()
    (tmp_path / "models/borrowed.py").write_text(BORROWED)
    monkeypatch.setattr(models, "__path__", [*models.__path__, str(tmp_path / "models")])


def add(space: Workspace, name: str, model: str, more: str = "") -> Method:
    """Another experiment of the study, with its runs made, as a method on its own."""
    file = space.settings.configs / "experiments" / f"{name}.toml"
    file.write_text(EXPERIMENT.format(name=name, model=model, more=more))
    run_all(space, space.experiment(name), "B")
    return Method(id=name, parts=(name,))


def test_the_card_has_what_the_service_needs(registry: Registry, short: Workspace, mixed: Method) -> None:
    _, card = registry.open(NAME, 1)
    assert (card.method, card.span, card.data_version, card.by) == (mixed, "B", "synthetic-0", "me")
    assert (card.protocol, card.last_origin, card.permit_sha256) == (short.protocol, date(2014, 10, 31), None)
    # who feeds another one goes first, with the years that only it needs
    assert [(name, tuple(part.runs)) for name, part in card.parts.items()] == [
        ("reference.ewma", ("B",)),
        ("reference.log_har", ("stack", "B")),
        ("neural.small", ("B",)),
    ]
    assert card.parts["reference.log_har"].fitted_to == date(2014, 10, 2)
    assert card.parts["reference.ewma"].experiment.model.params == {"decay": 0.94}  # the default, written out
    assert card.metrics.keys() == {"qlike_1", "qlike_5", "qlike_21"}
    assert all(np.isfinite([*card.metrics.values()]))


def test_a_method_without_its_runs_is_not_registered(fresh: Workspace, registry: Registry, mixed: Method) -> None:
    with pytest.raises(MissingRunError, match=r"quantlab run reference\.ewma --span B"):
        register(fresh, registry, mixed, "B", "another", "me")
    assert registry.versions("another") == ()


@pytest.mark.parametrize(
    ("more", "message"),
    [("keep_model = false", "does not keep its model"), ('data.placebo = "nothing"', "it is a control")],
)
def test_neither_is_what_cannot_speak_again(fresh: Workspace, registry: Registry, more: str, message: str) -> None:
    file = fresh.settings.configs / "experiments/odd.toml"
    file.write_text(EXPERIMENT.format(name="odd", model="reference.ewma", more=more))
    with pytest.raises(UserError, match=message):
        register(fresh, registry, Method(id="odd", parts=("odd",)), "B", "odd", "me")
    assert registry.versions("odd") == ()


def test_the_champion_moves_with_a_reason_and_goes_back_in_the_same_way(
    registry: Registry, short: Workspace, mixed: Method
) -> None:
    assert register(short, registry, mixed, "B", NAME, "me") == 2
    move(registry, short, NAME, "champion", 1, "the first one", "me")
    move(registry, short, NAME, "champion", 2, "newer runs", "me")
    move(registry, short, NAME, "champion", 1, "the second one was worse", "me")
    assert registry.find(f"{NAME}@champion") == (NAME, 1)
    assert [entry.reason for entry in registry.log(NAME)] == ["the first one", "newer runs", "the second one was worse"]
    with pytest.raises(UserError, match="say why"):
        move(registry, short, NAME, "champion", 2, " ", "me")


@pytest.mark.usefixtures("borrowed")
def test_who_cannot_be_served_is_not_the_champion_nor_is_who_reads_him(fresh: Workspace, registry: Registry) -> None:
    alone = add(fresh, "borrowed", "borrowed")
    fed = add(fresh, "fed", "reference.ewma", 'data.stacked.base = ["borrowed"]')
    for method in (alone, fed):
        register(fresh, registry, method, "B", method.id, "me")
        with pytest.raises(UnservableError, match=r"borrowed \(CC-BY-NC-4.0\)"):
            move(registry, fresh, method.id, "champion", 1, "because", "me")
        assert registry.aliases(method.id) == {}
        move(registry, fresh, method.id, "candidate", 1, "to look at it here", "me")


def test_a_licence_that_was_wrong_counts_from_the_day_it_is_corrected(
    registry: Registry, short: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card says what the code said on the day of the registration."""
    before = models.get

    def corrected(name: str) -> ModelSpec[Any]:
        spec = before(name)
        servable = name != "reference.log_har"
        return replace(spec, card=spec.card.model_copy(update={"servable": servable}))

    monkeypatch.setattr(models, "get", corrected)
    with pytest.raises(UnservableError, match=r"reference\.log_har"):
        move(registry, short, NAME, "champion", 1, "because", "me")


def test_a_model_that_does_not_repeat_itself_is_not_the_champion(
    registry: Registry, short: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every digest is right and the answers are others: another version of a library, for example."""
    honest = LogHar.predict

    def changed(self: LogHar, panel: Panel, origins: Rows) -> Forecast:
        said = honest(self, panel, origins)
        assert said.variance is not None
        return replace(said, variance=said.variance * np.float32(1.01))

    monkeypatch.setattr(LogHar, "predict", changed)
    with pytest.raises(UserError, match=r"reference\.log_har does not repeat"):
        move(registry, short, NAME, "champion", 1, "because", "me")
    assert registry.aliases(NAME) == {}


def test_neither_is_one_whose_answer_depends_on_the_company(
    registry: Registry, short: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A study asks for many origins at once, and the service for one."""
    honest = LogHar.predict

    def shy(self: LogHar, panel: Panel, origins: Rows) -> Forecast:
        said = honest(self, panel, origins)
        assert said.variance is not None
        return replace(said, variance=said.variance * np.float32(1.01 if len(origins) == 1 else 1.0))

    monkeypatch.setattr(LogHar, "predict", shy)
    with pytest.raises(UserError, match=r"reference\.log_har does not repeat"):
        move(registry, short, NAME, "champion", 1, "because", "me")


def test_a_changed_file_stops_the_champion(registry: Registry, short: Workspace) -> None:
    weights = next(registry.folder.rglob("model.npz"))
    weights.write_bytes(weights.read_bytes()[:-1] + b"x")
    with pytest.raises(AlteredVersionError, match=r"model\.npz"):
        move(registry, short, NAME, "champion", 1, "because", "me")


def test_the_version_does_not_need_the_runs_any_more(tmp_path: Path, registry: Registry, short: Workspace) -> None:
    elsewhere = replace(short, runs=RunStore(tmp_path / "nowhere"))
    move(registry, elsewhere, NAME, "champion", 1, "because", "me")
    assert registry.aliases(NAME) == {"champion": 1}


def test_a_step_that_nobody_has_written_stops_the_registration(
    registry: Registry, short: Workspace, mixed: Method
) -> None:
    unknown = mixed.model_copy(update={"steps": (Component(name="nowhere"),)})
    with pytest.raises(UserError, match="'nowhere' is not in"):
        register(short, registry, unknown, "B", "another", "me")
    assert registry.versions("another") == ()
