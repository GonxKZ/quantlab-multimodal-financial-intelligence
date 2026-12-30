"""The continuous integration runs the commands of the README, taken from the README."""

from pathlib import Path

import pytest

from ci.readme import commands, main

ROOT = Path(__file__).parents[2]


def test_only_the_blocks_of_bash_are_commands() -> None:
    text = "```bash\nuv sync\necho one # two\n```\n\n```text\nnot this\n```\n\n```bash\nmake \\\n  check\n```\n"
    assert commands(text) == ["uv sync\necho one # two", "make \\\n  check"]


def test_a_readme_without_commands_is_an_error() -> None:
    with pytest.raises(ValueError, match="no command"):
        commands("Nothing to run.")


def test_the_first_command_that_fails_stops_the_rest(tmp_path: Path) -> None:
    file = tmp_path / "README.md"
    file.write_text("```bash\ntrue\nfalse\ntouch after\n```\n")
    assert main([str(file)]) != 0
    assert not (tmp_path / "after").exists()


def test_the_readme_installs_and_runs_the_demonstration() -> None:
    first = commands((ROOT / "README.md").read_text(encoding="utf-8"))[0]
    assert "uv sync --frozen --extra cpu" in first
    assert "quantlab demo" in first
