"""Turn a network into a model of the walk-forward. The panel lives on the device; a batch is a list of positions."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from quantlab.contracts.forecasts import Cleanliness, Forecast
from quantlab.contracts.models import FitReport, FitWindow, ModelSpec, Runtime, Strict
from quantlab.contracts.panel import HORIZONS, Compact, Mask, Matrix, Panel, Rows, future_return, future_variance
from quantlab.errors import ConfigError
from quantlab.training._tensors import backward, load, numbers, save, set_seed, set_threads, step, tensor
from quantlab.training.heads import Head
from quantlab.training.inputs import Inputs, Places, Reading, arrange, corrected, hold_out, with_own
from quantlab.training.interfaces import Network, NetworkSpec, NeuralParams, TrainingParams
from quantlab.training.losses import LOSSES, mse_log

SMOKE = TrainingParams(context=21, batch=256, epoch_windows=1024, epochs=2)  # what the contract tests can afford
MOMENTUM = 0.9  # of plain gradient descent; AdamW keeps its own averages


@dataclass(frozen=True, slots=True)
class Lesson:
    """What a fit learns from, on the device."""

    inputs: Inputs
    truth: Tensor  # [T, N, H] in the terms of the loss
    taught: Places
    judged: Places | None  # by these it stops, when it may stop


class NeuralForecaster[P: Strict]:
    reading: Reading  # these three exist after `fit` or `read`: the panel says how many numbers there are to read
    network: Network
    head: Head

    def __init__(self, spec: NetworkSpec[P], params: NeuralParams[P], runtime: Runtime) -> None:
        self.spec, self.params, self.device = spec, params, torch.device(runtime.device)
        self.loss = LOSSES[params.training.loss]
        self.sections = spec.sampling == "sections"
        self.ends = tensor(np.asarray(HORIZONS) - 1, self.device)
        set_threads(runtime.threads)

    def build(self, reading: Reading) -> None:
        """A network and its head for these inputs, with the weights that the seed gives."""
        sizes = reading.sizes(self.params.training.context)
        self.reading = reading
        self.network = self.spec.build(self.params.network, sizes).to(self.device)
        self.head = self.loss.head(self.network.width).to(self.device)

    @property
    def parts(self) -> nn.ModuleDict:
        return nn.ModuleDict({"network": self.network, "head": self.head})

    def fit(self, panel: Panel, window: FitWindow, horizons: tuple[int, ...], seed: int) -> FitReport:
        set_seed(seed)
        return self.learn(self.prepare(panel, window))

    def prepare(self, panel: Panel, window: FitWindow) -> Lesson:
        """Everything that a fit reads, on the device, and a new network of that size."""
        training, panel = self.params.training, with_own(panel)
        self.build(Reading.of(panel, window, self.params))
        path, outcome = corrected(panel, self.params.offset), self._outcome(panel, window)
        # who is not in the universe on a day teaches nothing that day, and neither does a gap
        there = np.isfinite(path).all(-1) & panel.members
        there[: window.first + training.context] = there[window.last + 1 :] = False
        known = np.isfinite(outcome).all(-1) & there
        taught, judged = (known, None) if training.patience is None else hold_out(known)
        return Lesson(
            inputs=self.reading.load(panel, path, training.context, self.device),
            truth=tensor(np.nan_to_num(outcome).astype(np.float32), self.device),
            taught=self._places(there, taught),
            judged=None if judged is None else self._places(there, judged).spread(training.epoch_windows),
        )

    def _outcome(self, panel: Panel, window: FitWindow) -> Matrix:
        """[T, N, H] what the loss compares with. A variance can be zero, and its logarithm needs a floor."""
        if self.loss.seen == "return":
            return np.stack([future_return(panel, h).value for h in HORIZONS], -1)
        outcome = np.stack([future_variance(panel, h).value for h in HORIZONS], -1)
        if self.loss.seen == "variance":
            return outcome
        inside = slice(window.first, window.last + 1)
        past = panel.variance[inside][panel.members[inside] & (panel.variance[inside] > 0)]
        floor = np.quantile(past, 0.01) if len(past) else 1e-10
        return np.log(np.maximum(outcome, floor * np.asarray(HORIZONS)))

    def _places(self, there: Mask, known: Mask) -> Places:
        """The pairs with an outcome, or whoever was there in the origins that have some."""
        asked = there & known.any(1, keepdims=True) if self.sections else known
        return Places.at(*arrange(asked, sections=self.sections), asked, known, self.device)

    def learn(self, lesson: Lesson) -> FitReport:
        """Train, and keep the weights of the last epoch or, with `patience`, the ones that did best when judged."""
        training, parts, taught = self.params.training, self.parts, lesson.taught
        weights = list(parts.parameters())
        drawn = min(taught.size(training.epoch_windows), len(taught.rows))
        per_epoch = -(-drawn // taught.size(training.batch))
        total = max(training.epochs * per_epoch, 1)
        optimizer = _optimizer(training, weights)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda done: training.pace((done + 1) / total))
        curves: dict[str, list[float]] = {"loss": [], "gradient": []}
        if lesson.judged is not None:
            curves["held_out"] = [self._average(lesson, lesson.judged, self.loss.score)[0]]
        kept, chosen, diverged = _copy(parts), 0, False
        for epoch in range(1, training.epochs + 1 if drawn else 1):
            parts.train()
            done = list[Tensor]()
            for part in taught.take(torch.randperm(len(taught.rows), device=self.device)[:drawn]).split(training.batch):
                loss = self._mean(self._score(lesson, part, self.loss.score), part)
                optimizer.zero_grad(set_to_none=True)
                backward(loss)
                done += [loss.detach(), nn.utils.clip_grad_norm_(weights, training.clip or math.inf)]
                step(optimizer)
                schedule.step()
            seen = numbers(torch.stack(done))
            curves["loss"].append(sum(seen[::2]) / per_epoch)
            curves["gradient"] += seen[1::2]
            diverged = not all(map(math.isfinite, seen))
            if diverged:  # the weights are lost, and the ones of the epoch before are still good
                break
            if lesson.judged is not None:
                best = min(curves["held_out"])
                curves["held_out"].append(self._average(lesson, lesson.judged, self.loss.score)[0])
                if not curves["held_out"][-1] < best:
                    if epoch - chosen >= (training.patience or 1):
                        break
                    continue
            kept, chosen = _copy(parts), epoch
        parts.load_state_dict(kept)
        if self.loss.seen == "log" and chosen:
            errors = self._average(lesson, taught.spread(training.epoch_windows), mse_log)
            self.head.owed.copy_(torch.tensor(errors[1:]) / 2)
        return FitReport(
            parameters=sum(each.numel() for each in weights),
            details={
                "windows": int(taught.known.sum()),
                "steps": len(curves["gradient"]),
                "epoch": chosen,
                "diverged": diverged,
            },
            curves={name: tuple(values) for name, values in curves.items()},
            precision="float32",
            deterministic=self.device.type == "cpu",
        )

    def _outlook(self, inputs: Inputs, at: Places) -> tuple[Tensor, Tensor, Tensor]:
        """State [B, width], log variance over each horizon [B, H] and the daily path that was corrected [B, 21]."""
        batch = inputs.batch(at, sections=self.sections)
        path, state = self.network(batch)
        return state, torch.logcumsumexp(path + batch.offset, dim=1)[:, self.ends], batch.offset

    def _score(self, lesson: Lesson, at: Places, score: Callable[..., Tensor]) -> Tensor:
        """[S, W, H] the loss of each pair and horizon."""
        state, log_variance, offset = self._outlook(lesson.inputs, at)
        seen = lesson.truth[at.rows[:, None], at.columns].flatten(0, 1)
        if self.loss.seen == "return":
            # in units of the volatility that the network corrects: a calm company and a session weigh as much as a
            # nervous one and a month
            usual = torch.logcumsumexp(offset, dim=1)[:, self.ends]
            seen, log_variance = seen * torch.exp(-usual / 2), log_variance - usual
        return score(seen, **self.head(state, log_variance)).view(*at.columns.shape, -1)

    def _mean(self, scores: Tensor, at: Places) -> Tensor:
        """Over the pairs with an outcome. Who only accompanies them in a section has none."""
        return (scores.mean(-1) * at.known).sum() / at.known.sum() if self.sections else scores.mean()

    @torch.no_grad()
    def _average(self, lesson: Lesson, places: Places, score: Callable[..., Tensor]) -> tuple[float, ...]:
        """Mean of a score over all these places, and over each horizon."""
        self.parts.eval()
        total = torch.zeros(len(HORIZONS), device=self.device)
        for part in places.split(self.params.training.batch):
            total += (self._score(lesson, part, score) * part.known[..., None]).sum((0, 1))
        each = numbers(total / places.known.sum())
        return sum(each) / len(each), *each

    @torch.inference_mode()
    def predict(self, panel: Panel, origins: Rows) -> Forecast:
        self.parts.eval()
        context, panel = self.params.training.context, with_own(panel)
        path = corrected(panel, self.params.offset)
        asked = np.zeros_like(panel.members)
        asked[origins] = np.isfinite(path[origins]).all(-1) & (origins[:, None] + 1 >= context)
        rows, columns = arrange(asked, sections=self.sections)
        told = list[dict[str, Any]]()
        if len(rows):
            inputs = self.reading.load(panel, path, context, self.device)
            places = Places.at(rows, columns, asked & panel.members, asked, self.device)
            for part in places.split(self.params.training.batch):
                state, log_variance, _ = self._outlook(inputs, part)
                told.append(self.head.fields(self.head(state, log_variance)))
        real = asked[rows[:, None], columns]  # the rest fills a section up
        o, n = np.broadcast_to(np.searchsorted(origins, rows)[:, None], columns.shape)[real], columns[real]
        fields = dict[str, Compact]()
        for name, shape in self.head.shapes.items():
            values = fields[name] = np.full((*asked[origins].shape, len(HORIZONS), *shape), np.nan, np.float32)
            if told:
                values[o, n] = np.concatenate([part[name] for part in told])[real.reshape(-1)]
        clean = np.full(len(origins), Cleanliness.BUILT.value)
        return Forecast(origins=origins, horizons=HORIZONS, cleanliness=clean, **fields)

    def save(self, folder: Path) -> None:
        save(self.parts.state_dict(), folder / "model.safetensors")
        stored = {"params": self.params.model_dump(mode="json"), "reading": self.reading.model_dump(mode="json")}
        (folder / "model.json").write_text(json.dumps(stored))


def _optimizer(training: TrainingParams, weights: list[nn.Parameter]) -> torch.optim.Optimizer:
    rate, decay = training.learning_rate, training.weight_decay
    if training.optimizer == "sgd":
        return torch.optim.SGD(weights, rate, momentum=MOMENTUM, weight_decay=decay)
    # one operation for all the weights instead of a dozen: on a card, launching them is what takes the time
    return torch.optim.AdamW(weights, rate, weight_decay=decay, fused=weights[0].is_cuda)


def _copy(parts: nn.Module) -> dict[str, Tensor]:
    return {name: values.clone() for name, values in parts.state_dict().items()}


def _unread[P: Strict](spec: NetworkSpec[P], params: NeuralParams[P]) -> list[str]:
    """What somebody asks for and this network does not look at. The record of a run would say that it did."""
    asked = {"channels": params.channels, "slow": params.slow, "texts": params.texts}
    return [name for name, value in asked.items() if value and name not in spec.reads]


def network_model[P: Strict](spec: NetworkSpec[P]) -> ModelSpec[NeuralParams[P]]:
    """The `SPEC` of a module under `quantlab.models.neural` or `quantlab.models.fusion`."""
    params = NeuralParams[spec.params]

    def create(values: NeuralParams[P], runtime: Runtime) -> NeuralForecaster[P]:
        if unread := _unread(spec, values):
            raise ConfigError(f"{spec.card.name} does not read these settings: {', '.join(unread)}")
        return NeuralForecaster(spec, values, runtime)

    def read(folder: Path, runtime: Runtime) -> NeuralForecaster[P]:
        stored = json.loads((folder / "model.json").read_text())
        model = create(params.model_validate(stored["params"]), runtime)
        model.build(Reading.model_validate(stored["reading"]))
        model.parts.load_state_dict(load(folder / "model.safetensors"))
        return model

    creator: Callable[[NeuralParams[P], Runtime], NeuralForecaster[P]] = create
    smoke = params(network=spec.smoke, training=SMOKE)
    return ModelSpec(card=spec.card, params=params, create=creator, read=read, smoke=smoke)
