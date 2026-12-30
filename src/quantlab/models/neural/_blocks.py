"""What N-BEATS and N-HiTS share: small dense networks in a row, each one on what the ones before did not explain."""

from collections.abc import Iterable
from itertools import pairwise

import torch
from torch import Tensor, nn

from quantlab.training.interfaces import OF_VARIANCE, Batch, Network


def dense(inputs: int, width: int, layers: int, dropout: float) -> nn.Sequential:
    parts = list[nn.Module]()
    for before, after in pairwise([inputs] + [width] * layers):
        parts += [nn.Linear(before, after), nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*parts)


class Residual(Network):
    """Only the past variance enters, as a series of its average and another of its surprises, [B, 2, L].

    Each block gives its state and its part of the correction. From the state comes also the past that it explains,
    which the next one no longer sees; the last block has no next one.
    """

    def __init__(self, width: int, blocks: Iterable[nn.Module], explained: Iterable[nn.Module]) -> None:
        super().__init__()
        self.width = width
        self.blocks, self.explained = nn.ModuleList(blocks), nn.ModuleList(explained)

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        left = batch.history[..., :OF_VARIANCE].transpose(1, 2)
        paths, states = list[Tensor](), list[Tensor]()
        for number, block in enumerate(self.blocks):
            path, state = block(left)
            paths.append(path)
            states.append(state)
            if number < len(self.explained):
                left = left - self.explained[number](state).view_as(left)
        return torch.stack(paths).sum(0), torch.stack(states).mean(0)
