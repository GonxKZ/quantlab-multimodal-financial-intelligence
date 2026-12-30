"""N-BEATS (Oreshkin et al., 2020), its generic form: dense blocks that subtract what they have explained."""

from pydantic import Field
from torch import Tensor, nn

from quantlab.contracts.models import ModelCard, Strict
from quantlab.models.neural._blocks import Residual, dense
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import OF_VARIANCE, STEPS, NetworkSpec, Sizes, quiet


class Params(Strict):
    width: int = 128
    blocks: int = Field(default=3, ge=1)
    layers: int = Field(default=4, ge=1)
    dropout: float = Field(default=0.0, ge=0, lt=1)


class _Block(nn.Module):
    def __init__(self, params: Params, inputs: int) -> None:
        super().__init__()
        self.dense = dense(inputs, params.width, params.layers, params.dropout)
        self.path = quiet(params.width, STEPS)

    def forward(self, left: Tensor) -> tuple[Tensor, Tensor]:
        state = self.dense(left.flatten(1))
        return self.path(state), state


def build(params: Params, sizes: Sizes) -> Residual:
    inputs = OF_VARIANCE * sizes.length
    explained = (nn.Linear(params.width, inputs) for _ in range(params.blocks - 1))
    return Residual(params.width, (_Block(params, inputs) for _ in range(params.blocks)), explained)


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="nbeats",
            family="neural",
            summary="Dense blocks over the past variance, each one on what is left",
            sources=("https://arxiv.org/abs/1905.10437",),
        ),
        params=Params,
        build=build,
        smoke=Params(width=16, blocks=2, layers=2),
        reads=(),
    )
)
