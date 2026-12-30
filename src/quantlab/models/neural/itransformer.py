"""iTransformer (Liu et al., 2024): the past of each asset is one token, and the assets of a day ask each other."""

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
    layers: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.0, ge=0, lt=1)


class ITransformer(Network):
    def __init__(self, params: Params, sizes: Sizes) -> None:
        super().__init__()
        self.width = params.width
        self.embed = nn.Linear(sizes.length * sizes.channels, params.width)
        self.layers = nn.ModuleList(Attention(params.width, params.heads, params.dropout) for _ in range(params.layers))
        self.norm = nn.LayerNorm(params.width)
        self.path = quiet(params.width, STEPS)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        if batch.assets_per_origin is None:
            raise ValueError("a token per asset needs all the assets of each origin together")
        tokens = self.embed(batch.history.flatten(1)).unflatten(0, (-1, batch.assets_per_origin))
        present = batch.present.view(-1, 1, 1, batch.assets_per_origin)
        # who is not in the universe may ask, and so gets a forecast, but only it reads itself
        itself = torch.eye(batch.assets_per_origin, dtype=torch.bool, device=present.device)
        for layer in self.layers:
            tokens = layer(tokens, present | itself)
        state = self.norm(tokens).flatten(0, 1)
        return self.path(state), state


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="itransformer",
            family="neural",
            summary="Attention between the assets that were in the universe at each origin",
            sources=("https://arxiv.org/abs/2310.06625",),
        ),
        params=Params,
        build=ITransformer,
        smoke=Params(width=8, heads=2, layers=1),
        sampling="sections",
        reads=("channels",),
    )
)
