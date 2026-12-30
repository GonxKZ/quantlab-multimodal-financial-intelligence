"""Turn a network into a model of the walk-forward. The panel lives on the device; a batch is a list of positions."""

import json
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import HORIZONS, Panel, Rows, future_variance
from quantlab.errors import ConfigError
from quantlab.rolling import smooth
from quantlab.training._tensors import chunks, load, save, set_seed, set_threads, tensor
from quantlab.training.interfaces import STEPS, Batch, NetworkSpec, NeuralParams, Sizes, TrainingParams

SMOKE = TrainingParams(context=21, batch=256, epoch_windows=1024, epochs=2)  # what the contract tests can afford


class Scaling(Strict):
    mean: tuple[float, ...]
    deviation: tuple[float, ...]


def daily_path(variance: NDArray[np.floating]) -> NDArray[np.float32]:
    """[..., 21] log of the daily variance inside a forecast over 1, 5 and 21 sessions, [..., 3].

    It is constant between two horizons, and its sums give the three numbers back. Models that predict each horizon on
    their own can contradict themselves and leave nothing for the days in between: those days get at least a tenth of
    the average day, and the sums then come out larger.
    """
    edges = np.concatenate([np.zeros_like(variance[..., :1]), variance], -1)
    lengths = np.array([later - earlier for earlier, later in pairwise((0, *HORIZONS))], np.int64)
    least = 0.1 * variance / np.asarray(HORIZONS)
    daily = np.maximum(np.diff(edges, axis=-1) / lengths, least)
    with np.errstate(divide="ignore"):
        return np.repeat(np.log(daily), lengths, -1).astype(np.float32)


class NeuralForecaster[P: Strict]:
    def __init__(self, spec: NetworkSpec[P], params: NeuralParams[P], runtime: Runtime) -> None:
        self.spec, self.params, self.device = spec, params, torch.device(runtime.device)
        self.scaling = Scaling(mean=(), deviation=())
        set_threads(runtime.threads)
        self.network = spec.build(params.network, self._sizes())

    def _sizes(self) -> Sizes:
        return Sizes(length=self.params.training.context, channels=3, calendar=1)

    def _channels(self, panel: Panel) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Channels [T, N, C] without scale, and the log of the average variance that the network corrects."""
        level = np.log(np.maximum(smooth(panel.variance, 0.94), 1e-10))
        surprise = np.log(np.maximum(panel.variance, 1e-10)) - level
        standard = panel.returns / np.exp(level / 2)
        channels = np.stack([level, np.clip(surprise, -8, 8), np.clip(standard, -8, 8)], -1)
        return channels.astype(np.float32), level.astype(np.float32)

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        set_seed(seed)
        training = self.params.training
        raw, level = self._channels(panel)
        members = panel.members
        # who is not in the universe on a day teaches nothing that day, and neither does a gap
        past = raw[window.first : window.last + 1][members[window.first : window.last + 1]]
        self.scaling = Scaling(
            mean=tuple(np.nanmean(past, 0, dtype=np.float64).tolist()),
            deviation=tuple((np.nanstd(past, 0, dtype=np.float64) + 1e-6).tolist()),
        )
        targets = np.stack([future_variance(panel, h).value for h in HORIZONS], -1)
        path = self._offsets(panel, level)
        known = np.isfinite(targets).all(-1) & np.isfinite(path).all(-1) & members
        known[: window.first + training.context] = False
        rows, columns = np.nonzero(known)
        data, offsets = self._load(raw), tensor(path, self.device)
        truth = tensor(targets.astype(np.float32), self.device)
        where = tensor(np.stack([rows, columns], 1), self.device)
        self.network = self.spec.build(self.params.network, self._sizes()).to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(), training.learning_rate, weight_decay=training.weight_decay
        )
        steps = max(training.epochs * -(-min(training.epoch_windows, len(rows)) // training.batch), 1)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: training.pace((step + 1) / steps))
        curve: list[float] = []
        for _ in range(training.epochs):
            self.network.train()
            total = torch.zeros((), device=self.device)
            drawn = torch.randperm(len(where), device=self.device)[: training.epoch_windows]
            parts = chunks(where[drawn], training.batch)
            for pairs in parts:
                log_h = self._outlook(data, offsets, pairs)
                loss = (log_h + truth[pairs[:, 0], pairs[:, 1]] * torch.exp(-log_h)).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()  # pyright: ignore[reportUnknownMemberType]
                if training.clip is not None:
                    nn.utils.clip_grad_norm_(self.network.parameters(), training.clip)
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]
                schedule.step()
                total += loss.detach()
            curve.append(float(total) / len(parts))
        size = sum(p.numel() for p in self.network.parameters())
        return FitReport(
            parameters=size,
            details={"windows": len(rows), "steps": steps},
            curves={"loss": tuple(curve)},
            precision="float32",
            deterministic=self.device.type == "cpu",
        )

    def _offsets(self, panel: Panel, level: NDArray[np.float32]) -> NDArray[np.float32]:
        """[T, N, 1 or 21] what the network corrects: its own average, or what another model said at each close."""
        if self.params.offset == "ewma":
            return level[..., None]
        names = [f"forecast.{self.params.offset}.variance_{h}" for h in HORIZONS]
        return daily_path(np.stack([panel.features[name] for name in names], -1))

    def _load(self, raw: NDArray[np.float32]) -> Tensor:
        scaled = (raw - np.asarray(self.scaling.mean)) / np.asarray(self.scaling.deviation)
        return tensor(np.nan_to_num(scaled).astype(np.float32), self.device)  # a gap reads as an average day

    def _outlook(self, data: Tensor, offsets: Tensor, pairs: Tensor) -> Tensor:
        """Log variance over each horizon, [B, 3], from the path of daily variances."""
        back = torch.arange(self.params.training.context - 1, -1, -1, device=self.device)
        history = data[pairs[:, :1] - back, pairs[:, 1:]]
        offset = offsets[pairs[:, 0], pairs[:, 1]].expand(-1, STEPS)
        ahead = torch.zeros(len(pairs), STEPS, 1, device=self.device)
        present = torch.ones(len(pairs), dtype=torch.bool, device=self.device)
        path, _ = self.network(Batch(history=history, present=present, offset=offset, calendar=ahead))
        total = torch.logcumsumexp(path + offset, dim=1)
        return total[:, [h - 1 for h in HORIZONS]]

    @torch.inference_mode()
    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        self.network.eval()
        raw, level = self._channels(panel)
        path = self._offsets(panel, level)
        data, offsets = self._load(raw), tensor(path, self.device)
        out = np.full((len(origins), len(panel.assets), len(HORIZONS)), np.nan, np.float32)
        ready = np.isfinite(path[origins]).all(-1) & (origins[:, None] + 1 >= self.params.training.context)
        o, n = np.nonzero(ready)
        pairs = tensor(np.stack([origins[o], n], 1), self.device)
        log_h = torch.cat([self._outlook(data, offsets, part) for part in chunks(pairs, self.params.training.batch)])
        out[o, n] = torch.exp(log_h).float().cpu().numpy()
        clean = np.full(len(origins), Cleanliness.BUILT.value)
        return Forecast(origins=origins, horizons=HORIZONS, cleanliness=clean, variance=out)

    def save(self, folder: Path) -> None:
        save(self.network.state_dict(), folder / "model.safetensors")
        stored = {"params": self.params.model_dump(mode="json"), "scaling": self.scaling.model_dump()}
        (folder / "model.json").write_text(json.dumps(stored))


def _without_effect[P: Strict](params: NeuralParams[P]) -> list[str]:
    """What somebody asks for and nothing here reads. The record of a run would say that it was done."""
    given, usual = params.training, TrainingParams()
    ignored = [name for name in ("patience", "optimizer", "loss") if getattr(given, name) != getattr(usual, name)]
    return ignored + [name for name in ("channels", "slow", "texts") if getattr(params, name)]


def network_model[P: Strict](spec: NetworkSpec[P]) -> ModelSpec[NeuralParams[P]]:
    """The `SPEC` of a module under `quantlab.models.neural` or `quantlab.models.fusion`."""
    params = NeuralParams[spec.params]

    def create(values: NeuralParams[P], runtime: Runtime) -> NeuralForecaster[P]:
        if ignored := _without_effect(values):
            raise ConfigError(f"the training loop does not follow these settings yet: {', '.join(ignored)}")
        return NeuralForecaster(spec, values, runtime)

    def read(folder: Path, runtime: Runtime) -> NeuralForecaster[P]:
        stored = json.loads((folder / "model.json").read_text())
        model = create(params.model_validate(stored["params"]), runtime)
        model.scaling = Scaling.model_validate(stored["scaling"])
        model.network.load_state_dict(load(folder / "model.safetensors"))
        model.network.to(model.device)
        return model

    creator: Callable[[NeuralParams[P], Runtime], NeuralForecaster[P]] = create
    smoke = params(network=spec.smoke, training=SMOKE)
    return ModelSpec(card=spec.card, params=params, create=creator, read=read, smoke=smoke)
