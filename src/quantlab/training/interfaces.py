"""What the training loop and a network know about each other."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

from pydantic import Field, model_validator
from torch import Tensor, nn

from quantlab.contracts.models import ModelCard, Strict
from quantlab.contracts.panel import HORIZONS

STEPS = max(HORIZONS)
OWN: Final = ("level", "surprise", "standard")  # channels of every network, in this order and before any other
OF_VARIANCE: Final = 2  # how many of them say nothing but the past variance


@dataclass(frozen=True, slots=True)
class Batch:
    """What B pairs of origin and asset knew at the close. Everything is already on the device of the network."""

    history: Tensor  # [B, L, C] past sessions, oldest first, with the scale of the fit window
    present: Tensor  # [B] False for who is not in the universe or only fills a gap of a section: nobody may read it
    offset: Tensor  # [B, 21] log of the daily variance that the network corrects
    calendar: Tensor  # [B, 21, 7] days of `sessions.expected`: five weekdays, half session, last one of its quarter
    slow: Mapping[str, Tensor] = field(default_factory=dict[str, Tensor])  # modality -> [B, F] values and their age
    documents: Tensor | None = None  # [B, M, D] vectors of the last M texts, newest first
    has_document: Tensor | None = None  # [B, M]
    document_age: Tensor | None = None  # [B, M] sessions since each one, with the scale of the fit window
    assets_per_origin: int | None = None  # N when the batch holds whole cross-sections: B = origins * N


@dataclass(frozen=True, slots=True)
class Sizes:
    length: int
    channels: int
    calendar: int
    slow: Mapping[str, int] = field(default_factory=dict[str, int])
    document: int = 0


def quiet(inputs: int, outputs: int) -> nn.Linear:
    """The last layer of every network: weights and bias start at zero, so an untrained network corrects nothing."""
    layer = nn.Linear(inputs, outputs)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Network(nn.Module):
    """Base of every network. `width` is the size of the state that the heads of a distribution read."""

    width: int

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        """Correction of the daily log variance [B, 21] and state [B, width]."""
        raise NotImplementedError


class TrainingParams(Strict):
    context: int = 63
    batch: int = 2048
    epoch_windows: int = 100_000  # drawn anew in each epoch, so a longer fit window does not cost more
    epochs: int = 12  # 588 steps with these batches: measured, and four times as many do no better
    patience: int | None = Field(default=None, ge=1)  # epochs without improvement in the last tenth of the origins
    optimizer: Literal["adamw", "sgd"] = "adamw"
    learning_rate: float = 1e-2
    weight_decay: float = 1e-2
    schedule: Literal["constant", "cosine"] = "cosine"
    warmup: float = Field(default=0.1, ge=0, lt=1)  # share of the steps
    clip: float = Field(default=1.0, ge=0)  # longest gradient of a step; 0 leaves them all as they are
    loss: Literal["mse_log", "mae_log", "huber_log", "qlike", "pinball", "nll_normal", "nll_t", "crps_t"] = "qlike"

    def pace(self, done: float) -> float:
        """Share of the learning rate at a point of the fit, from 0 to 1: a linear start and half a cosine down."""
        if self.schedule == "constant":
            return 1.0
        if done < self.warmup:
            return done / self.warmup
        return (1 + math.cos(math.pi * (done - self.warmup) / (1 - self.warmup))) / 2


@dataclass(frozen=True, slots=True)
class NetworkSpec[P: Strict]:
    card: ModelCard
    params: type[P]
    build: Callable[[P, Sizes], Network]
    smoke: P
    sampling: Literal["windows", "sections"] = "windows"  # `sections`: all the assets of each origin together
    reads: tuple[Literal["channels", "slow"], ...] = ("channels", "slow")  # settings that it does not ignore


class NeuralParams[P: Strict](Strict):
    network: P  # may be left out when all its settings have a default
    training: TrainingParams = TrainingParams()
    offset: str = "ewma"  # what the network corrects: this average or a label of `DataConfig.stacked`
    channels: tuple[str, ...] = ()  # prefixes of the features that join level, surprise and standard return
    slow: dict[str, tuple[str, ...]] = Field(default_factory=dict)  # modality -> prefixes of its features
    texts: str | None = None  # name in `Panel.documents`
    memory: int = 8  # last texts of each company that the network sees

    @model_validator(mode="before")
    @classmethod
    def _usual_network(cls, values: object) -> object:
        return {"network": {}, **cast("dict[str, Any]", values)} if isinstance(values, dict) else values
