"""Long short-term memory (Hochreiter and Schmidhuber, 1997), with the forget gate that others added later."""

from functools import partial

from torch import nn

from quantlab.contracts.models import ModelCard
from quantlab.models.neural._recurrent import Params, Recurrent
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import NetworkSpec

SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="lstm",
            family="neural",
            summary="Long short-term memory over past sessions",
            sources=("https://arxiv.org/abs/1503.04069",),  # a review: the original could not be opened
        ),
        params=Params,
        build=partial(Recurrent, nn.LSTM),
        smoke=Params(width=8),
        reads=("channels",),
    )
)
