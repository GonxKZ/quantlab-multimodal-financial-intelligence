"""From the state of a network to the distribution of the return over each horizon.

The variance always comes from the daily path. A head adds the mean and the shape, in units of that volatility, and its
last layer starts at zero: before training it says a normal, or a t close to it, around zero.
"""

from collections.abc import Mapping
from typing import ClassVar, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import special
from torch import Tensor, nn
from torch.nn import functional

from quantlab.contracts.forecasts import ALPHAS, LEVELS
from quantlab.contracts.panel import HORIZONS
from quantlab.training.interfaces import quiet

LEAST_DEGREES: Final = 2.1  # at 2 the variance is infinite, and just above it the density is a needle
MOST_DEGREES: Final = 1e4  # a normal to four digits
USUAL_DEGREES: Final = 6.0  # above the least ones, where every fit starts
STEP: Final = 1e-3  # least distance between two quantiles, in deviations: all of them together have no variance
LIMIT: Final = 30.0  # of what a layer says about a shape: far beyond any healthy fit, and nothing overflows

_edges = np.concatenate([[0.0], (np.asarray(LEVELS)[1:] + np.asarray(LEVELS)[:-1]) / 2, [1.0]])
MASS: Final[NDArray[np.float64]] = np.diff(_edges)  # probability that each quantile stands for
NORMAL: Final[NDArray[np.float64]] = np.asarray(special.ndtri(LEVELS), np.float64)
KEPT: Final = float(MASS @ NORMAL**2)  # share of the variance of a normal that these quantiles show

type Fields = dict[str, NDArray[np.float64]]


class Head(nn.Module):
    """Only the variance. A fit in logarithms predicts their mean, and `owed` turns it into the mean of the variance."""

    shapes: ClassVar[Mapping[str, tuple[int, ...]]] = {"variance": ()}
    owed: Tensor  # [H] half the variance of the errors of the fit; zero for every other loss

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("owed", torch.zeros(len(HORIZONS)))

    def forward(self, state: Tensor, log_variance: Tensor) -> dict[str, Tensor]:
        """What the loss needs, [B, H] each one."""
        return {"log_variance": log_variance}

    def fields(self, said: Mapping[str, Tensor]) -> Fields:
        """What a `Forecast` carries, with the shapes of `shapes` behind [B, H]."""
        return {"variance": _numbers(torch.exp(said["log_variance"] + self.owed))}


class Normal(Head):
    shapes: ClassVar[Mapping[str, tuple[int, ...]]] = {
        "variance": (),
        "mean": (),
        "degrees": (),
        "quantiles": (len(LEVELS),),
        "shortfall": (len(ALPHAS),),
    }

    def __init__(self, width: int) -> None:
        super().__init__(width)
        self.place = quiet(width, len(HORIZONS))

    def forward(self, state: Tensor, log_variance: Tensor) -> dict[str, Tensor]:
        return {"log_variance": log_variance, "mean": self.place(state) * torch.exp(log_variance / 2)}

    def fields(self, said: Mapping[str, Tensor]) -> Fields:
        variance, mean = _numbers(torch.exp(said["log_variance"])), _numbers(said["mean"])
        size, z = np.sqrt(variance)[..., None], NORMAL[: len(ALPHAS)]
        tail = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi) / ALPHAS
        return {
            "variance": variance,
            "mean": mean,
            "degrees": np.full_like(variance, np.inf),
            "quantiles": mean[..., None] + size * NORMAL,
            "shortfall": mean[..., None] - size * tail,
        }


class StudentT(Head):
    shapes: ClassVar[Mapping[str, tuple[int, ...]]] = Normal.shapes

    def __init__(self, width: int) -> None:
        super().__init__(width)
        self.shape = quiet(width, 2 * len(HORIZONS))

    def forward(self, state: Tensor, log_variance: Tensor) -> dict[str, Tensor]:
        place, tail = self.shape(state).chunk(2, -1)
        degrees = LEAST_DEGREES + functional.softplus(tail + USUAL_DEGREES)
        return {
            "log_variance": log_variance,
            "mean": place * torch.exp(log_variance / 2),
            "degrees": degrees.clamp(max=MOST_DEGREES),
        }

    def fields(self, said: Mapping[str, Tensor]) -> Fields:
        variance, mean = _numbers(torch.exp(said["log_variance"])), _numbers(said["mean"])
        degrees = _numbers(said["degrees"])
        nu = degrees[..., None]
        size = np.sqrt(variance[..., None] * (nu - 2) / nu)
        z: NDArray[np.float64] = np.asarray(special.stdtrit(nu, LEVELS), np.float64)
        low = z[..., : len(ALPHAS)]
        density = np.exp(-special.betaln(0.5, nu / 2) - np.log(nu) / 2 - (nu + 1) / 2 * np.log1p(low**2 / nu))
        return {
            "variance": variance,
            "mean": mean,
            "degrees": degrees,
            "quantiles": mean[..., None] + size * z,
            "shortfall": mean[..., None] - size * density / ALPHAS * (nu + low**2) / (nu - 1),
        }


class Quantiles(Head):
    """The first quantile is free and the others add positive steps, so they never cross.

    Their size is not free: the variance of the path is the one that they imply, or a fit that only sees quantiles
    would leave it anywhere. It gives no density and says nothing below its first level.
    """

    shapes: ClassVar[Mapping[str, tuple[int, ...]]] = {"variance": (), "mean": (), "quantiles": (len(LEVELS),)}
    start: Tensor
    mass: Tensor

    def __init__(self, width: int) -> None:
        super().__init__(width)
        self.shape = quiet(width, len(HORIZONS) * len(LEVELS))
        gaps = np.log(np.expm1(np.diff(NORMAL) - STEP))  # softplus gives the distances of a normal back
        for name, values in (("start", np.concatenate([NORMAL[:1], gaps])), ("mass", MASS)):
            self.register_buffer(name, torch.tensor(values.tolist(), dtype=torch.float32), persistent=False)

    def forward(self, state: Tensor, log_variance: Tensor) -> dict[str, Tensor]:
        raw = self.shape(state).clamp(-LIMIT, LIMIT).view(*log_variance.shape, -1) + self.start
        path = torch.cat([raw[..., :1], functional.softplus(raw[..., 1:]) + STEP], -1).cumsum(-1)
        middle = (path * self.mass).sum(-1)
        spread = ((path - middle[..., None]) ** 2 * self.mass).sum(-1) / KEPT
        size = torch.exp(log_variance / 2) / torch.sqrt(spread)
        return {"log_variance": log_variance, "mean": middle * size, "quantiles": path * size[..., None]}

    def fields(self, said: Mapping[str, Tensor]) -> Fields:
        return {
            "variance": _numbers(torch.exp(said["log_variance"])),
            "mean": _numbers(said["mean"]),
            "quantiles": _numbers(said["quantiles"]),
        }


def _numbers(values: Tensor) -> NDArray[np.float64]:
    return np.asarray(values.double().cpu().numpy(), np.float64)
