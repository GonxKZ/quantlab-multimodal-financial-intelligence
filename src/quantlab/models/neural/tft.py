"""Temporal fusion transformer (Lim et al., 2019): it weighs its inputs, reads them in order and then asks the past.

It knows three kinds of input: the past sessions, the timetable of the next ones, which is announced, and slow variables
that count as fixed for one forecast.
"""

import math

import torch
from pydantic import Field
from torch import Tensor, nn
from torch.nn import functional

from quantlab.contracts.models import ModelCard, Strict
from quantlab.training.forecaster import network_model
from quantlab.training.interfaces import STEPS, Batch, Network, NetworkSpec, Sizes, quiet


class Params(Strict):
    width: int = 32
    heads: int = Field(default=4, ge=1)
    dropout: float = Field(default=0.0, ge=0, lt=1)


class _Each(nn.Module):
    """One linear layer for each variable, all of them in one operation: [..., V, inputs] to [..., V, outputs]."""

    def __init__(self, variables: int, inputs: int, outputs: int) -> None:
        super().__init__()
        bound = 1 / math.sqrt(inputs)  # the same start as `nn.Linear`
        self.weight = nn.Parameter(torch.empty(variables, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(variables, outputs).uniform_(-bound, bound))

    def forward(self, values: Tensor) -> Tensor:
        return torch.einsum("...vi,vio->...vo", values, self.weight) + self.bias


class _Gate(nn.Module):
    """Adds to one path as much of another as a gate lets through, and normalises."""

    def __init__(self, inputs: int, outputs: int, dropout: float, variables: int | None = None) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.open = _layer(inputs, 2 * outputs, variables)
        self.norm = nn.LayerNorm(outputs)

    def forward(self, path: Tensor, new: Tensor) -> Tensor:
        return self.norm(path + functional.glu(self.open(self.drop(new)), -1))


class _Residual(nn.Module):
    """Gated residual network: a small dense network that a gate can switch off. `about` is what never changes."""

    def __init__(
        self,
        inputs: int,
        width: int,
        outputs: int,
        dropout: float,
        *,
        about: bool = False,
        variables: int | None = None,
    ) -> None:
        super().__init__()
        self.same = nn.Identity() if inputs == outputs else _layer(inputs, outputs, variables)
        self.first, self.second = _layer(inputs, width, variables), _layer(width, width, variables)
        self.about = nn.Linear(width, width, bias=False) if about else None
        self.gate = _Gate(width, outputs, dropout, variables)

    def forward(self, values: Tensor, about: Tensor | None = None) -> Tensor:
        inner = self.first(values)
        if self.about is not None and about is not None:
            inner = inner + self.about(about)
        return self.gate(self.same(values), self.second(functional.elu(inner)))


class _Selection(nn.Module):
    """A vector for each variable, and their mean with weights that depend on all of them: [..., V] to [..., width]."""

    def __init__(self, variables: int, width: int, dropout: float, *, about: bool = False) -> None:
        super().__init__()
        self.embed = _Each(variables, 1, width)
        self.each = _Residual(width, width, width, dropout, variables=variables)
        self.weigh = _Residual(variables * width, width, variables, dropout, about=about)

    def forward(self, values: Tensor, about: Tensor | None = None) -> Tensor:
        vectors = self.embed(values[..., None])
        weights = self.weigh(vectors.flatten(-2), about).softmax(-1)
        return torch.einsum("...v,...vo->...o", weights, self.each(vectors))


class _Question(nn.Module):
    """Attention with several heads that share their values, so that their mean says which session was read."""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.size, self.dropout = heads, width // heads, dropout
        self.question = nn.Linear(width, heads * self.size)
        self.key = nn.Linear(width, heads * self.size)
        self.value = nn.Linear(width, self.size)
        self.join = nn.Linear(self.size, width, bias=False)

    def forward(self, asking: Tensor, told: Tensor, readable: Tensor) -> Tensor:
        question = self.question(asking).unflatten(-1, (self.heads, self.size)).transpose(1, 2)
        key = self.key(told).unflatten(-1, (self.heads, self.size)).transpose(1, 2)
        value = self.value(told)[:, None].expand(-1, self.heads, -1, -1)
        dropout = self.dropout if self.training else 0.0
        return self.join(functional.scaled_dot_product_attention(question, key, value, readable, dropout).mean(1))


class Tft(Network):
    readable: Tensor

    def __init__(self, params: Params, sizes: Sizes) -> None:
        super().__init__()
        self.width = width = params.width
        fixed, dropout = sum(sizes.slow.values()), params.dropout
        self.slow = _Selection(fixed, width, dropout) if fixed else None
        # what never changes says four things: which variables matter, where the reading starts (twice) and what to ask
        roles = 4 if fixed else 0
        self.roles = nn.ModuleList(_Residual(width, width, width, dropout) for _ in range(roles))
        self.past = _Selection(sizes.channels, width, dropout, about=bool(fixed))
        self.ahead = _Selection(sizes.calendar, width, dropout, about=bool(fixed))
        self.reader, self.writer = nn.LSTM(width, width, batch_first=True), nn.LSTM(width, width, batch_first=True)
        self.read = _Gate(width, width, dropout)
        self.enrich = _Residual(width, width, width, dropout, about=bool(fixed))
        self.ask = _Question(width, params.heads, dropout)
        self.asked = _Gate(width, width, dropout)
        self.dense = _Residual(width, width, width, dropout)
        self.last = _Gate(width, width, dropout)
        self.path = quiet(width, 1)
        # a day of the horizon reads the past and the days before it
        readable = torch.ones(STEPS, sizes.length + STEPS, dtype=torch.bool).tril(sizes.length)
        self.register_buffer("readable", readable, persistent=False)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        which = start = about = None
        if self.slow is not None:
            fixed = self.slow(torch.cat([*batch.slow.values()], -1))
            which, state, memory, about = (role(fixed) for role in self.roles)
            which, about, start = which[:, None], about[:, None], (state[None], memory[None])
        past, ahead = self.past(batch.history, which), self.ahead(batch.calendar, which)
        read, end = self.reader(past, start)
        written, _ = self.writer(ahead, end)
        local = self.read(torch.cat([past, ahead], 1), torch.cat([read, written], 1))
        rich = self.enrich(local, about)
        asking = rich[:, -STEPS:]
        found = self.asked(asking, self.ask(asking, rich, self.readable))
        days = self.last(local[:, -STEPS:], self.dense(found))
        return self.path(days)[..., 0], days.mean(1)


def _layer(inputs: int, outputs: int, variables: int | None) -> nn.Module:
    return nn.Linear(inputs, outputs) if variables is None else _Each(variables, inputs, outputs)


SPEC = network_model(
    NetworkSpec(
        card=ModelCard(
            name="tft",
            family="neural",
            summary="Selection of variables, gates and attention over the past, the timetable and slow variables",
            sources=("https://arxiv.org/abs/1912.09363",),
        ),
        params=Params,
        build=Tft,
        smoke=Params(width=8, heads=2),
    )
)
