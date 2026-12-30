"""The eight losses of a fit. Each one compares what was seen with what was said, one number per row and horizon.

Three look at the logarithm of the variance and QLIKE at the variance itself. The other four score the distribution of
the return, so they also teach its mean and its tails. The variance is always the one of the distribution, never the
square of its scale.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional

from quantlab.contracts.forecasts import LEVELS
from quantlab.training.heads import Head, Normal, Quantiles, StudentT

LINE: Final = 1.0  # from this error on, Huber grows like the absolute one: a variance 2.7 times larger or smaller
REACH: Final = 9.0  # deviations beyond which a density is not worth integrating: less than 1e-17 is left
_nodes, _weights = np.polynomial.legendre.leggauss(32)
NODES, WEIGHTS = tuple((_nodes + 1) / 2), tuple(_weights / 2)  # of the integral of a smooth function from 0 to 1


def mse_log(seen: Tensor, log_variance: Tensor) -> Tensor:
    return (seen - log_variance) ** 2


def mae_log(seen: Tensor, log_variance: Tensor) -> Tensor:
    return (seen - log_variance).abs()


def huber_log(seen: Tensor, log_variance: Tensor) -> Tensor:
    return functional.huber_loss(log_variance, seen, reduction="none", delta=LINE)


def qlike(seen: Tensor, log_variance: Tensor) -> Tensor:
    return log_variance + seen * torch.exp(-log_variance)


def pinball(seen: Tensor, quantiles: Tensor, **_: Tensor) -> Tensor:
    """Mean over `LEVELS`. Quantile loss is another name of the same function."""
    levels = torch.tensor(LEVELS, dtype=quantiles.dtype, device=quantiles.device)
    short = seen[..., None] - quantiles
    return torch.maximum(levels * short, (levels - 1) * short).mean(-1)


def nll_normal(seen: Tensor, log_variance: Tensor, mean: Tensor) -> Tensor:
    """Minus the log density. Without a mean, and with the observed variance as the square of `seen`, half of QLIKE."""
    return (math.log(2 * math.pi) + log_variance + (seen - mean) ** 2 * torch.exp(-log_variance)) / 2


def nll_t(seen: Tensor, log_variance: Tensor, mean: Tensor, degrees: Tensor) -> Tensor:
    size, z, nu = _standard(seen, log_variance, mean, degrees)
    return (torch.log(size) - _log_density(z, nu)).to(seen.dtype)


def crps_t(seen: Tensor, log_variance: Tensor, mean: Tensor, degrees: Tensor) -> Tensor:
    """Closed form of Jordan, Krüger and Lerch (2018): the area between the distribution and the step at `seen`."""
    size, z, nu = _standard(seen, log_variance, mean, degrees)
    spread = 2 * torch.sqrt(nu) / (nu - 1) * torch.exp(_log_beta(nu - 0.5) - 2 * _log_beta(nu / 2))
    near = 2 * torch.exp(_log_density(z, nu)) * (nu + z**2) / (nu - 1)
    return (size * (z * central_mass(z, nu) + near - spread)).to(seen.dtype)


def central_mass(z: Tensor, nu: Tensor) -> Tensor:
    """Probability between -z and z of a Student t, with the sign of z. PyTorch has neither it nor its slope.

    With z = sqrt(nu) tan(a) the density becomes a power of a cosine over a short stretch. 32 points give 8 decimals.
    """
    end = torch.atan(z / torch.sqrt(nu))
    far = REACH / torch.sqrt(nu - 1)
    end = torch.maximum(torch.minimum(end, far), -far)
    nodes = torch.tensor(NODES, dtype=end.dtype, device=end.device)
    weights = torch.tensor(WEIGHTS, dtype=end.dtype, device=end.device)
    inside = torch.exp((nu - 1)[..., None] * torch.log(torch.cos(end[..., None] * nodes)))
    return 2 * end * (inside * weights).sum(-1) * torch.exp(-_log_beta(nu / 2))


def _standard(seen: Tensor, log_variance: Tensor, mean: Tensor, degrees: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Scale, distance to the mean and degrees, in 64 bits: with many degrees two huge numbers almost cancel."""
    nu = degrees.double()
    size = torch.exp(log_variance.double() / 2) * torch.sqrt((nu - 2) / nu)
    return size, (seen.double() - mean.double()) / size, nu


def _log_density(z: Tensor, nu: Tensor) -> Tensor:
    return -_log_beta(nu / 2) - torch.log(nu) / 2 - (nu + 1) / 2 * torch.log1p(z**2 / nu)


def _log_beta(half: Tensor) -> Tensor:
    """Of one half and another number."""
    return math.lgamma(0.5) + torch.lgamma(half) - torch.lgamma(half + 0.5)


@dataclass(frozen=True, slots=True)
class Loss:
    score: Callable[..., Tensor]  # of the outcome and of what the head says, by name
    seen: Literal["log", "variance", "return"]  # what the outcome is
    head: type[Head]


LOSSES: Final[Mapping[str, Loss]] = {
    "mse_log": Loss(mse_log, "log", Head),
    "mae_log": Loss(mae_log, "log", Head),
    "huber_log": Loss(huber_log, "log", Head),
    "qlike": Loss(qlike, "variance", Head),
    "pinball": Loss(pinball, "return", Quantiles),
    "nll_normal": Loss(nll_normal, "return", Normal),
    "nll_t": Loss(nll_t, "return", StudentT),
    "crps_t": Loss(crps_t, "return", StudentT),
}
