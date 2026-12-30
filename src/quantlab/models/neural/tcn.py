"""Temporal convolutional network (Bai, Kolter and Koltun, 2018): convolutions that skip sessions and only look back."""

from itertools import pairwise

from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.utils.parametrizations import weight_norm

from quantlab.contracts.models import ModelCard, Strict
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import STEPS, Batch, Network, NetworkSpec, Sizes, quiet


class Params(Strict):
    width: int = 32
    kernel: int = Field(default=7, ge=2)  # sessions that one convolution joins
    dropout: float = Field(default=0.0, ge=0, lt=1)  # of whole channels


class _Block(nn.Module):
    """Two convolutions with the same gap between sessions, added to what came in."""

    def __init__(self, inputs: int, outputs: int, kernel: int, gap: int, dropout: float) -> None:
        super().__init__()
        self.before = (kernel - 1) * gap  # empty sessions in front, so that no output sees a later input
        self.first = weight_norm(nn.Conv1d(inputs, outputs, kernel, dilation=gap))
        self.second = weight_norm(nn.Conv1d(outputs, outputs, kernel, dilation=gap))
        self.same = nn.Identity() if inputs == outputs else nn.Conv1d(inputs, outputs, 1)
        self.drop = nn.Dropout1d(dropout)

    def forward(self, channels: Tensor) -> Tensor:
        inner = self.drop(functional.relu(self.first(functional.pad(channels, (self.before, 0)))))
        inner = self.drop(functional.relu(self.second(functional.pad(inner, (self.before, 0)))))
        return functional.relu(self.same(channels) + inner)


class Tcn(Network):
    def __init__(self, params: Params, sizes: Sizes) -> None:
        super().__init__()
        self.width = params.width
        blocks = 1  # the gap doubles in each one, and there are as many as it takes to see the whole context
        while 1 + 2 * (params.kernel - 1) * (2**blocks - 1) < sizes.length:
            blocks += 1
        widths = pairwise([sizes.channels] + [params.width] * blocks)
        self.blocks = nn.Sequential(
            *(_Block(a, b, params.kernel, 2**k, params.dropout) for k, (a, b) in enumerate(widths))
        )
        self.path = quiet(params.width, STEPS)

    def states(self, history: Tensor) -> Tensor:
        """[B, L, width] one state for each session, made of that one and the ones before."""
        return self.blocks(history.transpose(1, 2)).transpose(1, 2)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        last = self.states(batch.history)[:, -1]
        return self.path(last), last


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="tcn",
            family="neural",
            summary="Dilated causal convolutions over past sessions",
            sources=("https://arxiv.org/abs/1803.01271",),
        ),
        params=Params,
        build=Tcn,
        smoke=Params(width=8, kernel=3),
        reads=("channels",),
    )
)
