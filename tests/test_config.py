from datetime import date
from pathlib import Path
from typing import Any

import pytest

from quantlab import sessions
from quantlab.config import ExperimentConfig, Protocol, Refit, SearchConfig, digest, expand, named, read
from quantlab.contracts.runs import Method
from quantlab.errors import ConfigError, UnknownNameError, UserError

ROOT = Path(__file__).parents[1]
DEMO = ROOT / "src/quantlab/demo"


@pytest.mark.parametrize(
    ("folder", "kind"), [("experiments", ExperimentConfig), ("search", SearchConfig), ("methods", Method)]
)
@pytest.mark.parametrize("configs", [ROOT / "configs", DEMO], ids=["study", "demo"])
def test_every_file_is_valid_and_says_its_own_name(configs: Path, folder: str, kind: type[Any]) -> None:
    for file in (configs / folder).rglob("*.toml"):
        name = ".".join(file.relative_to(configs / folder).with_suffix("").parts)
        assert isinstance(named(configs / folder, name, kind), kind)


@pytest.mark.parametrize("name", ["configs/protocol.toml", "src/quantlab/demo/protocol.toml"])
def test_every_protocol_is_valid(name: str) -> None:
    protocol = read(ROOT / name, Protocol)
    walk = protocol.schedule(Refit(window="expanding", every=504), "B")
    assert walk.first < protocol.scored["B"].first
    assert walk.last < protocol.sealed_from


def test_a_validation_span_cannot_reach_the_sealed_period(tmp_path: Path) -> None:
    file = tmp_path / "late.toml"
    file.write_text((ROOT / "configs/protocol.toml").read_text().replace("last = 2018-12-31", "last = 2019-01-02"))
    with pytest.raises(ConfigError, match="reaches the sealed period"):
        read(file, Protocol)


def test_the_text_encoder_knows_nothing_of_what_is_scored(tmp_path: Path) -> None:
    file = tmp_path / "read.toml"
    protocol = (ROOT / "configs/protocol.toml").read_text()
    file.write_text(protocol.replace("text_cutoff = 2018-12-31", "text_cutoff = 2019-12-31"))
    with pytest.raises(ConfigError, match="has read part of it"):
        read(file, Protocol)


def test_the_study_opens_in_2019() -> None:
    assert read(ROOT / "configs/protocol.toml", Protocol).sealed_from == date(2019, 1, 2)


def test_an_unknown_field_is_an_error(tmp_path: Path) -> None:
    file = tmp_path / "typo.toml"
    file.write_text((ROOT / "configs/experiments/reference/log_har.toml").read_text().replace("every", "evry"))
    with pytest.raises(ConfigError, match="evry"):
        read(file, ExperimentConfig)


@pytest.mark.parametrize("file", sorted((ROOT / "configs/search").rglob("*.toml")), ids=lambda file: file.stem)
def test_a_search_always_draws_the_same_settings(file: Path) -> None:
    search = read(file, SearchConfig)
    drawn = expand(search)
    assert drawn == expand(search)
    assert len({digest(config) for config in drawn}) == search.trials


def test_who_fits_nothing_starts_when_its_level_will_be_known() -> None:
    protocol = read(ROOT / "configs/protocol.toml", Protocol)
    days, _ = sessions.between(protocol.shortly_before("2"), protocol.scored["2"].first)
    assert len(days) == 250 + 21 + 1


def changed(experiment: ExperimentConfig, **changes: Any) -> ExperimentConfig:
    return ExperimentConfig.model_validate(experiment.model_dump() | changes)


def test_the_fingerprint_is_of_what_decides_the_numbers() -> None:
    protocol = read(DEMO / "protocol.toml", Protocol)
    experiment = read(DEMO / "experiments/reference/log_har.toml", ExperimentConfig)

    def print_of(experiment: ExperimentConfig = experiment, protocol: Protocol = protocol, seed: int = 0) -> str:
        return experiment.fingerprint(protocol, "B", protocol.schedule(experiment.refit, "B"), seed)

    def moved(**dates: date) -> Protocol:
        spans = protocol.spans | {"B": protocol.spans["B"].model_copy(update=dates)}
        return protocol.model_copy(update={"spans": spans})

    base = print_of()
    assert base == print_of(changed(experiment, id="another", hypothesis="It wins", keep_model=False, seeds={"B": 3}))
    assert base == print_of(protocol=protocol.model_copy(update={"evaluated_rank": 1, "left_out": ()}))
    assert base == print_of(protocol=moved(text_cutoff=date(2012, 12, 31)))  # it reads no text
    others = [
        print_of(seed=1),
        print_of(changed(experiment, model={"name": "reference.log_har", "params": {"averages": [1, 5]}})),
        print_of(changed(experiment, refit={"window": "rolling", "every": 22})),
        print_of(changed(experiment, data={"features": ["market.momentum"]})),
        print_of(protocol=moved(first=date(2013, 1, 3))),
        print_of(protocol=moved(last=date(2014, 12, 30))),
        print_of(protocol=moved(fit_from=date(2010, 1, 5))),
        print_of(protocol=moved(panel_from=date(2010, 1, 5))),
        print_of(protocol=protocol.model_copy(update={"market": "GLX"})),
    ]
    assert len({base, *others}) == len(others) + 1
    reader = changed(experiment, data={"texts": ["filing"]})
    assert print_of(reader) != print_of(reader, moved(text_cutoff=date(2012, 12, 31)))


def test_a_name_never_leaves_its_folder(tmp_path: Path) -> None:
    text = (DEMO / "experiments/reference/log_har.toml").read_text()
    (tmp_path / "x.toml").write_text(text.replace("reference.log_har", "../x", 1))
    (tmp_path / "experiments").mkdir()
    for name in ("../x", "..x", "/etc/passwd", "", ".", "a..b", "a/b", "a\\b", "a\0b", "A b"):
        with pytest.raises(UserError, match="is not a name"):
            named(tmp_path / "experiments", name, ExperimentConfig)


def test_an_unknown_name_says_which_ones_there_are() -> None:
    with pytest.raises(
        UnknownNameError, match=r"'trees\.nothing' is not in .*experiments; there are: .*reference\.log_har"
    ):
        named(DEMO / "experiments", "trees.nothing", ExperimentConfig)


def test_a_file_has_to_say_its_own_name(tmp_path: Path) -> None:
    (tmp_path / "copy.toml").write_text((DEMO / "experiments/reference/log_har.toml").read_text())
    with pytest.raises(ConfigError, match=r"copy\.toml says that it is 'reference\.log_har'"):
        named(tmp_path, "copy", ExperimentConfig)


@pytest.mark.parametrize("text", ["id = ", 'id = "x"'])
def test_the_error_of_a_file_names_the_file(tmp_path: Path, text: str) -> None:
    (tmp_path / "broken.toml").write_text(text)
    with pytest.raises(ConfigError, match=r"broken\.toml"):
        read(tmp_path / "broken.toml", ExperimentConfig)
