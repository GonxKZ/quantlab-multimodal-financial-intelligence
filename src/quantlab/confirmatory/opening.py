"""Open the test period: with a plan that the main branch of the remote already has, and leaving a line each time.

The line is a `Permit`. The walk-forward and the evaluator read the last one, and without it nobody predicts or scores
a sealed session.
"""

import subprocess
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from quantlab.config import digest
from quantlab.contracts.runs import Permit, Plan, Study
from quantlab.errors import ConfigError, UserError
from quantlab.experiments import settings_digest
from quantlab.walkforward import SealedPeriodError
from quantlab.workspace import Workspace


def published(file: Path, branch: str = "main") -> tuple[str, Plan]:
    """The last commit of that branch of `origin`, asked at this moment, and the plan that it has in that place."""
    file = file.resolve()

    def git(*arguments: str) -> str:
        done = subprocess.run(  # noqa: S603 - the arguments are the ones below
            ["git", "-C", str(file.parent), *arguments],  # noqa: S607 - wherever the person has it
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode:
            raise SealedPeriodError(f"git {arguments[0]} could not look for the published plan: {done.stderr.strip()}")
        return done.stdout.strip()

    place = file.relative_to(git("rev-parse", "--show-toplevel")).as_posix()
    git("fetch", "--quiet", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
    commit = git("rev-parse", f"refs/remotes/origin/{branch}")
    if not git("ls-tree", commit, place):
        raise SealedPeriodError(
            f"{place} is not on the {branch} branch of the remote: a plan is merged and then opened"
        )
    try:
        return commit, Plan.model_validate_json(git("show", f"{commit}:{place}"))
    except ValidationError as error:
        raise ConfigError(f"{place} on the {branch} branch of the remote: {error}") from error


def open_published(space: Workspace, reason: str, branch: str = "main") -> Permit:
    """What `quantlab plan open` does. Two plans are the same when their settings are, whatever the order of a file."""
    commit, theirs = published(space.results / "plan.json", branch)
    if digest(theirs) != digest(space.plan()):
        raise SealedPeriodError(f"the plan of this folder is not the one on the {branch} branch of the remote")
    return open_test(space, commit, reason)


def open_test(space: Workspace, commit: str, reason: str) -> Permit:
    """Add a line to `openings.jsonl` if the plan still describes this workspace. `commit` is where it is published.

    A rehearsal, which has no remote, comes here directly.
    """
    if not reason.strip():
        raise UserError("every opening says why")
    plan, sealed = space.plan(), space.protocol.spans["test"]
    broken = [
        f"the settings of '{name}'"
        for name, settings in plan.experiments.items()
        if settings_digest(space.experiment(name)) != settings
    ]
    if changed := [*_changed(space, plan), *broken]:
        raise SealedPeriodError(f"{' and '.join(changed)} changed after the plan was written")
    permit = Permit(
        plan_sha256=digest(plan),
        commit=commit,
        experiments=plan.experiments,
        first=sealed.first,
        last=sealed.last,
        opened_at=datetime.now(UTC),
        reason=reason,
    )
    with (space.results / "openings.jsonl").open("a", encoding="utf-8") as file:
        file.write(permit.model_dump_json() + "\n")
    return permit


def granted(space: Workspace, study: Study) -> Permit:
    """The permit to score a study of the test period, if it is the one that the plan announced."""
    permit = space.permit()
    if permit is None:
        raise SealedPeriodError(f"window {study.window} is sealed until somebody opens the plan: quantlab plan open")
    plan = space.plan()
    if study.id not in {planned.id for planned in plan.studies}:
        raise SealedPeriodError(f"the study '{study.id}' is not in the plan")
    changed = [] if digest(plan) == permit.plan_sha256 else ["the plan"]
    changed += _changed(space, plan)
    changed += [] if study in plan.studies else [f"the study '{study.id}'"]
    for name in (study.reference, *study.methods):
        changed += [] if space.method(name) in plan.methods else [f"the method '{name}'"]
    if changed:
        raise SealedPeriodError(f"{' and '.join(changed)} changed after the plan was opened")
    return permit


def _changed(space: Workspace, plan: Plan) -> list[str]:
    same = {
        "the protocol": plan.protocol_sha256 == digest(space.protocol),
        "the data": plan.data_version == space.tables.version,
    }
    return [what for what, equal in same.items() if not equal]
