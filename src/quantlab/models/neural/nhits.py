"""N-HiTS (Challu et al., 2023): the blocks of N-BEATS, each one at its own pace, from slow to fast."""

from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional

from quantlab.contracts.models import ModelCard, Strict
from quantlab.models.neural._blocks import Residual, dense
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import OF_VARIANCE, STEPS, NetworkSpec, Sizes, quiet


class Params(Strict):
    width: int = 128
    paces: tuple[int, ...] = Field(default=(21, 5, 1), min_length=1)  # sessions that each block joins: month, week, day
    layers: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.0, ge=0, lt=1)


class _Block(nn.Module):
    """It sees the largest value of each stretch, and answers with one point per stretch joined by straight lines."""

    def __init__(self, params: Params, length: int, pace: int) -> None:
        super().__init__()
        self.pace = pace
        self.dense = dense(OF_VARIANCE * _points(length, pace), params.width, params.layers, params.dropout)
        self.path = quiet(params.width, _points(STEPS, pace))

    def forward(self, left: Tensor) -> tuple[Tensor, Tensor]:
        state = self.dense(functional.max_pool1d(left, self.pace, ceil_mode=True).flatten(1))
        return functional.interpolate(self.path(state)[:, None], STEPS, mode="linear")[:, 0], state


def _points(length: int, pace: int) -> int:
    return -(-length // pace)


def _explained(width: int, length: int, pace: int) -> nn.Sequential:
    points = _points(length, pace)
    return nn.Sequential(
        nn.Linear(width, OF_VARIANCE * points),
        nn.Unflatten(1, (OF_VARIANCE, points)),
        nn.Upsample(length, mode="linear"),
    )


def build(params: Params, sizes: Sizes) -> Residual:
    blocks = (_Block(params, sizes.length, pace) for pace in params.paces)
    return Residual(params.width, blocks, (_explained(params.width, sizes.length, pace) for pace in params.paces[:-1]))


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="nhits",
            family="neural",
            summary="Dense blocks over the past variance at several paces, each one on what is left",
            sources=("https://arxiv.org/abs/2201.12886",),
        ),
        params=Params,
        build=build,
        smoke=Params(width=16),
        reads=(),
    )
)
