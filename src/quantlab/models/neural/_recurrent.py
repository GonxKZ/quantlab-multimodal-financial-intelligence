"""A recurrent network over the past sessions of one asset. It answers from its last state."""

from pydantic import Field
from torch import Tensor, nn

from quantlab.contracts.models import Strict
from quantlab.training.interfaces import STEPS, Batch, Network, Sizes, quiet


class Params(Strict):
    width: int = 64
    layers: int = 1
    dropout: float = Field(default=0.0, ge=0, lt=1)  # of the last state, and between layers when there are several


class Recurrent(Network):
    def __init__(self, cell: type[nn.GRU] | type[nn.LSTM], params: Params, sizes: Sizes) -> None:
        super().__init__()
        self.width = params.width
        between = params.dropout if params.layers > 1 else 0.0
        self.recurrent = cell(sizes.channels, params.width, params.layers, batch_first=True, dropout=between)
        self.drop = nn.Dropout(params.dropout)
        self.path = quiet(params.width, STEPS)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        states: Tensor = self.recurrent(batch.history)[0]
        last = self.drop(states[:, -1])
        return self.path(last), last
