"""One linear layer over the same inputs, loss and loop: the control that tells what the other eight add."""

import torch
from torch import Tensor

from quantlab.contracts.models import ModelCard, Strict
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import STEPS, Batch, Network, NetworkSpec, Sizes, quiet


class Params(Strict):
    calendar: bool = False  # also the timetable of the horizon, to stand next to a network that reads it


class Linear(Network):
    def __init__(self, params: Params, sizes: Sizes) -> None:
        super().__init__()
        self.calendar = params.calendar
        self.width = sizes.length * sizes.channels + sum(sizes.slow.values())
        self.width += STEPS * sizes.calendar if params.calendar else 0
        self.path = quiet(self.width, STEPS)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        read = [batch.history.flatten(1), *batch.slow.values()]
        state = torch.cat([*read, batch.calendar.flatten(1)] if self.calendar else read, -1)
        return self.path(state), state


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(name="linear", family="neural", summary="Linear layer over past sessions, without hidden ones"),
        params=Params,
        build=Linear,
        smoke=Params(),
    )
)
