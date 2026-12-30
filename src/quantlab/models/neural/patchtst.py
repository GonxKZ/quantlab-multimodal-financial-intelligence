"""PatchTST (Nie et al., 2023): each channel on its own, cut into stretches that ask each other."""

import torch
from pydantic import Field
from torch import Tensor, nn

from quantlab.contracts.models import ModelCard, Strict
from quantlab.models.neural._attention import Attention
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import STEPS, Batch, Network, NetworkSpec, Sizes, quiet


class Params(Strict):
    width: int = 64
    heads: int = Field(default=4, ge=1)
    layers: int = Field(default=3, ge=1)
    patch: int = Field(default=7, ge=1)  # sessions in a stretch
    dropout: float = Field(default=0.0, ge=0, lt=1)


class PatchTst(Network):
    """It reads the three channels of every network and no others: with twelve, a step took 294 ms and 3.8 GB."""

    def __init__(self, params: Params, sizes: Sizes) -> None:
        super().__init__()
        patches = sizes.length // params.patch
        self.patch, self.seen = params.patch, patches * params.patch
        self.width = sizes.channels * patches * params.width
        self.embed = nn.Linear(params.patch, params.width)
        self.place = nn.Parameter(torch.randn(patches, params.width) / params.width**0.5)
        self.layers = nn.Sequential(
            *(Attention(params.width, params.heads, params.dropout) for _ in range(params.layers))
        )
        self.norm = nn.LayerNorm(params.width)
        self.drop = nn.Dropout(params.dropout)
        self.path = quiet(self.width, STEPS)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        channels = batch.history[:, -self.seen :].transpose(
            1, 2
        )  # the oldest sessions that fill no stretch are left out
        patches = channels.flatten(0, 1).unflatten(-1, (-1, self.patch))
        told = self.norm(self.layers(self.embed(patches) + self.place))
        state = self.drop(told.reshape(len(batch.history), -1))
        return self.path(state), state


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="patchtst",
            family="neural",
            summary="Attention between stretches of seven sessions, channel by channel",
            sources=("https://arxiv.org/abs/2211.14730",),
        ),
        params=Params,
        build=PatchTst,
        smoke=Params(width=8, heads=2, layers=1),
        reads=(),
    )
)
