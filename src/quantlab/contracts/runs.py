"""Documents that a run leaves on disk, and the ones that seal the test period."""

from datetime import date, datetime
from typing import Literal

from pydantic import JsonValue

from quantlab.contracts.models import Component, ModelCard, Precision, Strict

SpanName = Literal["A", "stack", "B", "test"]  # what one walk predicts
WindowName = Literal["A", "B", "1", "2"]  # what is scored together


class Artifact(Strict):
    path: str
    sha256: str
    bytes: int


class Hardware(Strict):
    cpu: str
    threads: int
    gpu: str | None
    driver: str | None
    versions: dict[str, str]
    peak_ram_mib: int
    peak_gpu_mib: int | None


class RunRecord(Strict):
    """`run.json`. Written once, inside a folder that nobody modifies later."""

    schema_version: Literal[1] = 1
    id: str
    experiment: str
    hypothesis: str | None
    state: Literal["finished", "failed", "interrupted"]
    started_at: datetime
    seconds: float
    commit: str | None  # None outside a repository, as in the demonstration of an installed package
    clean_tree: bool
    command: tuple[str, ...]
    config: dict[str, JsonValue]  # with every default written out
    protocol_sha256: str
    lock_sha256: str | None
    fingerprint: str  # settings, dates and seed: `ExperimentConfig.fingerprint`
    code: str  # digest of the modules of this package that made it; another one brings a warning, not a new run
    inputs: tuple[str, ...]  # runs whose forecasts it read
    span: SpanName
    data_version: str  # name of the release
    tables: dict[str, str]  # digest of each table that it read: while they are the same, repeating it is useless
    truth: str  # digest of the tables that decide the outcomes: only runs that share it are scored together
    card: ModelCard
    parameters: int
    seed: int
    precision: Precision | None  # None when no fit ended
    deterministic: bool
    first_origin: date
    last_origin: date
    hardware: Hardware
    fits: tuple[dict[str, JsonValue], ...]  # one per refit: dates, epochs, optimiser, scheduler, loss
    metrics: dict[str, float]  # empty in the test span
    artifacts: tuple[Artifact, ...]
    permit_sha256: str | None  # plan that allowed origins of the test period
    error: str | None


class Contrast(Strict):
    id: str
    hypothesis: str
    study: str  # it says the window and the rows
    quantity: Literal["variance", "return", "tail", "distribution"]
    horizon: int
    candidate: str
    reference: str
    metric: Literal["qlike", "squared_error", "fz0", "quantile_loss"]
    condition: Literal["high_volatility"] | None = None
    confirmatory: bool
    ordinates: int  # m of Coroneo and Iacone
    smallest_that_matters: float | None  # relative; None where no percentage makes sense
    expected: float  # gain of the candidate on those same dates; optimistic, because it was chosen there
    noise: float  # c, over the two validation spans together; a fusion only has the second one
    detectable: float  # with that noise, alone; Holm asks for more
    decidable: bool  # detectable < |expected|; only these enter the correction and get a verdict


class Method(Strict):
    """What competes, one file under `configs/methods`: one or more experiments, averaged, with their steps.

    The seeds of each experiment are averaged first; how many there are, the experiment says.
    """

    id: str
    parts: tuple[str, ...]  # experiments, by id
    part_steps: tuple[Component, ...] = ()  # applied to each part before the average: the correction of the level
    steps: tuple[Component, ...] = ()  # applied to the average: the tail


class Study(Strict):
    """One file under `configs/studies`: methods scored on the rows where all of them give a number.

    A method that says nothing about most assets goes to a study of its own, or it would leave the others without rows.
    """

    id: str
    window: WindowName
    reference: str  # a method, or an experiment on its own with the level corrected
    methods: tuple[str, ...]
    places: int | None = None  # of the universe that is scored; None: the ones of the protocol


class Plan(Strict):
    """`results/plan.json`. It is on the main branch before the test period is opened."""

    schema_version: Literal[1] = 1
    protocol_sha256: str
    data_version: str
    experiments: dict[str, str]  # id -> digest of its settings; the sealed span runs these and no other
    weights: dict[str, str]  # pretrained model -> digest of its weights
    methods: tuple[Method, ...]
    studies: tuple[Study, ...]
    contrasts: tuple[Contrast, ...]
    correction: Literal["holm"] = "holm"
    alpha: float = 0.05


class Permit(Strict):
    """Proof that a plan is published. The walk-forward refuses sealed origins without it."""

    plan_sha256: str
    commit: str
    experiments: dict[str, str]  # copied from the plan
    first: date
    last: date
    opened_at: datetime
    reason: str
