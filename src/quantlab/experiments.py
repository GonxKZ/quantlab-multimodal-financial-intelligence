"""Run experiments and leave them on disk. What is already done is not repeated, and what was cut goes on."""

from quantlab.config import ExperimentConfig, SearchConfig
from quantlab.contracts.runs import RunRecord, SpanName
from quantlab.workspace import Workspace


def settings_digest(experiment: ExperimentConfig) -> str:
    """Of the data, the model with its defaults, the refits and the seeds: what a plan promises to run."""
    raise NotImplementedError


def run(space: Workspace, experiment: ExperimentConfig, span: SpanName, seed: int, *, again: bool = False) -> RunRecord:
    """One seed over one span. In the sealed one it needs a permit that names these same settings."""
    raise NotImplementedError


def run_all(space: Workspace, experiment: ExperimentConfig, span: SpanName) -> tuple[RunRecord, ...]:
    """Every seed that the experiment asks for in that span."""
    raise NotImplementedError


def search(space: Workspace, config: SearchConfig, span: SpanName) -> tuple[RunRecord, ...]:
    """Every trial, over the whole span if the file says so and from its first scored origin if not."""
    raise NotImplementedError
