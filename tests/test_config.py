from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from quantlab import sessions
from quantlab.config import ExperimentConfig, Protocol, Refit, SearchConfig, digest, expand, read

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("file", sorted((ROOT / "configs/experiments").rglob("*.toml")), ids=lambda file: file.stem)
def test_every_experiment_file_is_valid(file: Path) -> None:
    assert len(digest(read(file, ExperimentConfig))) == 64


@pytest.mark.parametrize("name", ["configs/protocol.toml", "src/quantlab/demo/protocol.toml"])
def test_every_protocol_is_valid(name: str) -> None:
    protocol = read(ROOT / name, Protocol)
    walk = protocol.schedule(Refit(window="expanding", every=504), "B")
    assert walk.first < protocol.scored["B"].first
    assert walk.last < protocol.sealed_from


def test_a_validation_span_cannot_reach_the_sealed_period(tmp_path: Path) -> None:
    file = tmp_path / "late.toml"
    file.write_text((ROOT / "configs/protocol.toml").read_text().replace("last = 2018-12-31", "last = 2019-01-02"))
    with pytest.raises(ValidationError, match="reaches the sealed period"):
        read(file, Protocol)


def test_the_text_encoder_knows_nothing_of_what_is_scored(tmp_path: Path) -> None:
    file = tmp_path / "read.toml"
    protocol = (ROOT / "configs/protocol.toml").read_text()
    file.write_text(protocol.replace("text_cutoff = 2018-12-31", "text_cutoff = 2019-12-31"))
    with pytest.raises(ValidationError, match="has read part of it"):
        read(file, Protocol)


def test_the_study_opens_in_2019() -> None:
    assert read(ROOT / "configs/protocol.toml", Protocol).sealed_from == date(2019, 1, 2)


def test_an_unknown_field_is_an_error(tmp_path: Path) -> None:
    file = tmp_path / "typo.toml"
    file.write_text((ROOT / "configs/experiments/reference/log_har.toml").read_text().replace("every", "evry"))
    with pytest.raises(ValidationError, match="evry"):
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
