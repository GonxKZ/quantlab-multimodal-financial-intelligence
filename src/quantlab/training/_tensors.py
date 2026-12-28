"""The calls of PyTorch and safetensors whose own types are incomplete. No other module needs an exception."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import safetensors.torch as files
import torch
from numpy.typing import NDArray
from torch import Tensor


def tensor(values: NDArray[Any], device: torch.device) -> Tensor:
    return torch.from_numpy(values).to(device)  # pyright: ignore[reportUnknownMemberType]


def chunks(values: Tensor, size: int) -> tuple[Tensor, ...]:
    return torch.split(values, size)  # pyright: ignore[reportUnknownMemberType]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]


def save(weights: Mapping[str, Tensor], file: Path) -> None:
    files.save_file({name: value.contiguous() for name, value in weights.items()}, file)  # pyright: ignore[reportUnknownMemberType]


def load(file: Path) -> dict[str, Tensor]:
    return files.load_file(file)  # pyright: ignore[reportUnknownMemberType]
