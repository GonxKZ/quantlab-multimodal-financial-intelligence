"""What a person types, from the arguments to what the terminal shows."""

import re
import shutil
from pathlib import Path

import pytest

from quantlab import demo
from quantlab.cli import main
from quantlab.config import ExperimentConfig
from quantlab.contracts.runs import RunRecord
from quantlab.runs import RunStore

DEMO = Path(demo.__file__).parent
README = Path(__file__).parents[1] / "README.md"


@pytest.fixture(autouse=True)
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An empty place to work, with the short study as configuration."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUANTLAB_CONFIGS", str(DEMO))
    return tmp_path


def records(folder: Path) -> list[RunRecord]:
    return list(RunStore(folder / "runs").records())


def test_run_shows_its_name_and_its_scores_and_does_nothing_twice(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    order = ["run", "reference.ewma", "--span", "A"]
    assert main(order) == 0
    first = capsys.readouterr().out
    (record,) = records(folder)
    line = next(line for line in first.splitlines() if record.id in line)
    assert line.split()[:4] == [record.id, "reference.ewma", "A", "0"]
    assert line.split()[4:7] == [f"{record.metrics[f'qlike_{h}']:.4f}" for h in (1, 5, 21)]
    assert main(order) == 0
    assert capsys.readouterr().out == first
    assert main([*order, "--again"]) == 0
    assert len(records(folder)) == 2


def test_run_goes_over_every_seed(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "neural.gru", "--span", "B"]) == 0
    assert sorted(record.seed for record in records(folder)) == [0, 1]
    assert len(re.findall(r"neural\.gru +B +[01] ", capsys.readouterr().out)) == 2


def test_run_on_newer_data_leaves_the_protocol_alone(folder: Path) -> None:
    assert main(["run", "reference.ewma", "--span", "A", "--data-version", "3"]) == 0
    assert [record.data_version for record in records(folder)] == ["synthetic-3"]


def test_search_shows_what_each_trial_changes(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", "reference.log_har", "--span", "A"]) == 0
    lines = capsys.readouterr().out.splitlines()
    trials = {record.experiment: ExperimentConfig.model_validate(record.config).model for record in records(folder)}
    assert trials.keys() == {"reference.log_har-00", "reference.log_har-01"}
    for name, model in trials.items():
        changes = f"averages={model.params['averages']} floor_quantile={model.params['floor_quantile']}"
        assert next(line for line in lines if name in line).endswith(changes)


@pytest.mark.parametrize(
    ("order", "message"),
    [
        ("run nothing --span A", "error: 'nothing' is not in "),
        ("run ../protocol --span A", "error: '../protocol' is not a name"),
        ("run reference.ewma --span test", "error: origins from 2015-01-02 on wait for a plan"),
        ("search reference.ewma --span A", "error: 'reference.ewma' is not in "),
        ("run reference.ewma --span A --data-version newest", "error: 'newest' is not the seed"),
    ],
)
def test_a_mistake_is_one_line_and_leaves_nothing(
    folder: Path, capsys: pytest.CaptureFixture[str], order: str, message: str
) -> None:
    assert main(order.split()) == 1
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith(message)
    assert list(folder.iterdir()) == []


@pytest.mark.parametrize(
    ("file", "was", "becomes", "order", "message"),
    [
        ("experiments/reference/ewma.toml", "[model]", "[modell]", "run", "ewma.toml: "),
        ("experiments/reference/ewma.toml", "[refit]", "[model.params]\ndcay = 1\n[refit]", "run", "dcay"),
        (
            "experiments/reference/ewma.toml",
            "every = 252",
            "every = 252\nleast = 900",
            "run",
            "900 sessions are needed",
        ),
        ("experiments/reference/ewma.toml", "[model]", '[data]\ntexts = ["filing"]\n[model]', "run", "text_cutoff"),
        ("protocol.toml", 'market = "SPX"', 'market = "XYZ"', "run", "no asset is called 'XYZ'"),
        ("search/reference/log_har.toml", "trials = 2", "trials = 50", "search", "50 trials but only 4 combinations"),
    ],
)
def test_a_mistake_in_a_file_is_explained_without_a_trace(
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    file: str,
    was: str,
    becomes: str,
    order: str,
    message: str,
) -> None:
    changed = shutil.copytree(DEMO, folder / "configs") / file
    changed.write_text(changed.read_text().replace(was, becomes, 1))
    monkeypatch.setenv("QUANTLAB_CONFIGS", str(folder / "configs"))
    name = "reference.ewma" if order == "run" else "reference.log_har"
    assert main([order, name, "--span", "A"]) == 1
    said = capsys.readouterr().err
    assert said.startswith("error: ")
    assert message in said


@pytest.mark.parametrize("order", ["demo", "run reference.ewma --span A", "search reference.log_har --span A"])
def test_a_wrong_variable_is_one_line_in_every_command(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], order: str
) -> None:
    monkeypatch.setenv("QUANTLAB_THREADS", "x")
    assert main(order.split()) == 1
    said = capsys.readouterr()
    assert (said.out, said.err.count("\n")) == ("", 1)
    assert said.err.startswith("error: QUANTLAB_THREADS: ")


def test_a_folder_without_configuration_says_so(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("QUANTLAB_CONFIGS")
    assert main(["run", "reference.ewma", "--span", "A"]) == 1
    assert capsys.readouterr().err == "error: configs/protocol.toml: No such file or directory\n"


def test_stopping_with_the_keyboard_is_not_a_failure_of_the_program(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stopped(*arguments: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("quantlab.models.reference.ewma.Ewma.predict", stopped)
    assert main(["run", "reference.ewma", "--span", "A"]) == 130
    assert "Traceback" not in capsys.readouterr().err
    assert [record.state for record in records(folder)] == ["interrupted"]


def test_the_demonstration_compares_two_models_and_says_that_the_market_is_invented(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.copytree(DEMO, folder / "configs")
    before = sorted(folder.rglob("*"))
    assert main(["demo"]) == 0
    said = capsys.readouterr().out
    assert "invented" in said
    for name in ("reference.ewma", "reference.log_har"):
        line = next(line for line in said.splitlines() if line.startswith(name))
        assert len(re.findall(r" -?\d+\.\d{4}", line)) == 3
    assert sorted(folder.rglob("*")) == before
    assert main(["demo", "--seed", "1"]) == 0
    assert capsys.readouterr().out != said


def test_the_readme_shows_what_the_demonstration_prints(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo"]) == 0
    assert capsys.readouterr().out in README.read_text(encoding="utf-8")
