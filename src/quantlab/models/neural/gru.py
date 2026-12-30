"""Gated recurrent unit over the past sessions of one asset."""

from torch import Tensor, nn

from quantlab.contracts.models import ModelCard, Strict
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import STEPS, Batch, Network, NetworkSpec, Sizes, quiet


class Params(Strict):
    width: int = 64
    layers: int = 1


class Gru(Network):
    def __init__(self, params: Params, sizes: Sizes) -> None:
        super().__init__()
        self.width = params.width
        self.recurrent = nn.GRU(sizes.channels, params.width, params.layers, batch_first=True)
        self.path = quiet(params.width, STEPS)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        states: Tensor = self.recurrent(batch.history)[0]
        return self.path(states[:, -1]), states[:, -1]


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(name="gru", family="neural", summary="Gated recurrent unit over past sessions"),
        params=Params,
        build=Gru,
        smoke=Params(width=8),
    )
)
