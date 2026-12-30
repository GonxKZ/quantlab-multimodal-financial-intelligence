"""Gated recurrent unit (Cho et al., 2014): two gates decide what to forget and what to write."""

from functools import partial

from torch import nn

from quantlab.contracts.models import ModelCard
from quantlab.models.neural._recurrent import Params, Recurrent
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import NetworkSpec

SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="gru",
            family="neural",
            summary="Gated recurrent unit over past sessions",
            sources=("https://arxiv.org/abs/1406.1078",),
        ),
        params=Params,
        build=partial(Recurrent, nn.GRU),
        smoke=Params(width=8),
        reads=("channels",),
    )
)
