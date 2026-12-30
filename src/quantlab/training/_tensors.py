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


def numbers(values: Tensor) -> list[float]:
    return values.tolist()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]


def backward(loss: Tensor) -> None:
    loss.backward()  # pyright: ignore[reportUnknownMemberType]


def step(optimizer: torch.optim.Optimizer) -> None:
    optimizer.step()  # pyright: ignore[reportUnknownMemberType]


def compile_whole(network: torch.nn.Module) -> None:
    network.compile()  # pyright: ignore[reportUnknownMemberType]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]


def set_threads(number: int) -> None:
    """PyTorch takes every core if nobody says otherwise, and on a busy machine it ends later for that."""
    torch.set_num_threads(number)


def card() -> tuple[str, int]:
    """Name of the graphics card and the most memory that this process took of it, in MiB."""
    return torch.cuda.get_device_name(), torch.cuda.max_memory_allocated() // 2**20


def save(weights: Mapping[str, Tensor], file: Path) -> None:
    files.save_file({name: value.contiguous() for name, value in weights.items()}, file)  # pyright: ignore[reportUnknownMemberType]


def load(file: Path) -> dict[str, Tensor]:
    return files.load_file(file)  # pyright: ignore[reportUnknownMemberType]
