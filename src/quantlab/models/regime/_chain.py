"""Linear regressions with two states that a hidden Markov chain switches (Hamilton, 1989), for many series at once.

    y[t] = x[t]'b[s] + e[t]     e[t] ~ N(0, v[s])     s[t] is 0 or 1, and stays where it was with probability stay[s]

`walk` only looks back: what it says about a session does not change when others are added. `estimate` looks at the
whole series that it learns from, as maximum likelihood does; its probabilities may weigh a regression of that same
fit, and nothing else.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quantlab.contracts.panel import Mask, Matrix
from quantlab.models.reference._regression import Cube, least_squares, usable

ROUNDS, CLOSE = 200, 1e-3  # steps of the EM algorithm, and the gain in log likelihood that is not worth another one
RACE = 10  # steps that each starting point runs before the best one goes on alone
STUCK = 1e-4  # least probability of a change of state: without it the chain could never leave one


@dataclass(frozen=True, slots=True)
class Chain:
    beta: NDArray[np.float64]  # [N, 2, K]
    spread: Matrix  # [N, 2] variance of the error
    stay: Matrix  # [N, 2]

    @property
    def usual(self) -> Matrix:
        """[N] share of the sessions that the second state takes in the long run."""
        leave = 1 - self.stay
        return leave[:, 0] / leave.sum(1)

    def of(self, rows: NDArray[np.intp]) -> "Chain":
        return Chain(self.beta[rows], self.spread[rows], self.stay[rows])


@dataclass(frozen=True, slots=True)
class Walk:
    """Probability of the second state, [N, T]."""

    before: Matrix  # with the sessions before each one: what a forecast may use
    after: Matrix  # with that session too
    value: Matrix  # [N] log likelihood


def walk(chain: Chain, x: Cube, y: Matrix, start: Matrix | None = None) -> Walk:
    """Follow the chain. Before the first session the second state has probability `start`, or its usual one."""
    x, y, use = usable(x, y)
    return _forward(chain, x, y, use, chain.usual if start is None else start)


def estimate(x: Cube, y: Matrix) -> tuple[Chain, Matrix, Matrix]:
    """The chain that makes each series most likely, its log likelihood, and [N, T] the probability of the second state.

    The second state is the one where y is larger. A session without a value says nothing, and the chain goes on.
    """
    x, y, use = usable(x, y)
    whole = least_squares(x, y)
    error = y - _fitted(x, whole)
    least = np.maximum(1e-3 * (error**2).sum(1) / np.maximum(use.sum(1), 1), 1e-12)
    runs = [_climb(x, y, use, least, _large(each, use), RACE) for each in (y, np.abs(error))]
    late = np.where((runs[0][1] >= runs[1][1])[:, None], runs[0][2], runs[1][2])
    chain, value, late = _climb(x, y, use, least, late, ROUNDS)
    level = np.einsum("nk,njk->nj", x.sum(1), chain.beta)
    turned = level[:, 0] > level[:, 1]
    order = np.where(turned[:, None], [1, 0], [0, 1])
    row = np.arange(len(y))[:, None]
    ordered = Chain(chain.beta[row, order], chain.spread[row, order], chain.stay[row, order])
    return ordered, value, np.where(turned[:, None], 1 - late, late)


def _large(values: Matrix, use: Mask) -> Matrix:
    """A first guess of the second state: the sessions above the average of the series."""
    average = np.where(use, values, 0).sum(1) / np.maximum(use.sum(1), 1)
    return np.where(use, values > average[:, None], 0.5)


def _climb(x: Cube, y: Matrix, use: Mask, least: Matrix, late: Matrix, rounds: int) -> tuple[Chain, Matrix, Matrix]:
    """The EM algorithm from a first guess of the probabilities. Each series stops on its own."""
    seen = np.maximum.accumulate(use, 1) & np.maximum.accumulate(use[:, ::-1], 1)[:, ::-1]  # between first and last
    stay = np.full((len(y), 2), 0.95)
    chain, late, value = _maximise(x, y, use, least, late, stay), late.copy(), np.full(len(y), -np.inf)
    moving = np.arange(len(y))
    for _ in range(rounds):
        if not len(moving):
            break
        parts = x[moving], y[moving], use[moving]
        now = chain.of(moving)
        walked = _forward(now, *parts, now.usual)
        probability, stay = _backward(now, walked, seen[moving])
        better = _maximise(*parts, least[moving], probability, stay)
        gained = walked.value - value[moving]
        late[moving], value[moving] = probability, walked.value
        chain.beta[moving], chain.spread[moving], chain.stay[moving] = better.beta, better.spread, better.stay
        moving = moving[gained >= CLOSE]
    return chain, value, late


def _forward(chain: Chain, x: Cube, y: Matrix, use: Mask, start: Matrix) -> Walk:
    """The filter of Hamilton. Each density is divided by the larger one of its session, so nothing vanishes."""
    spread = chain.spread[:, None]
    error = y[..., None] - x @ np.swapaxes(chain.beta, 1, 2)
    log = np.where(use[..., None], -0.5 * (np.log(2 * np.pi * spread) + error**2 / spread), 0.0)
    top = log.max(-1)
    low, high = (np.exp(log[..., state] - top).T for state in (0, 1))
    leave, pull = 1 - chain.stay[:, 0], chain.stay.sum(1) - 1
    before, after, total = np.empty_like(low), np.empty_like(low), np.empty_like(low)
    ahead = start
    for t in range(len(low)):
        before[t] = ahead
        up = ahead * high[t]
        total[t] = up + (1 - ahead) * low[t]
        after[t] = up / total[t]
        ahead = leave + pull * after[t]
    return Walk(before.T, after.T, top.sum(1) + np.log(total).sum(0))


def _backward(chain: Chain, walked: Walk, seen: Mask) -> tuple[Matrix, Matrix]:
    """The smoother of Kim: the same probability once the whole series is known, and how often the chain stayed."""
    before, after, inside = walked.before.T, walked.after.T, (seen[:, :-1] & seen[:, 1:]).T
    late = np.empty_like(after)
    late[-1] = after[-1]
    stayed, there = np.zeros((2, len(chain.stay))), np.zeros((2, len(chain.stay)))
    low, high = chain.stay.T
    for t in range(len(after) - 2, -1, -1):
        up, down = late[t + 1] / before[t + 1], (1 - late[t + 1]) / (1 - before[t + 1])
        both_high, both_low = after[t] * high * up, (1 - after[t]) * low * down
        late[t] = both_high + after[t] * (1 - high) * down
        stayed += np.where(inside[t], [both_low, both_high], 0)
        there += np.where(inside[t], [1 - late[t], late[t]], 0)
    return late.T, np.where(there > 0, stayed / np.maximum(there, 1e-300), 0.5).T


def _maximise(x: Cube, y: Matrix, use: Mask, least: Matrix, late: Matrix, stay: Matrix) -> Chain:
    """One regression for each state, weighted by its probability. A state that nobody visits copies the other one."""
    beta, spread = np.empty((len(y), 2, x.shape[2])), np.empty((len(y), 2))
    for state, share in enumerate((1 - late, late)):
        weight = np.where(use, share + 1e-6, 0)
        beta[:, state] = least_squares(x, y, weight)
        error = (y - _fitted(x, beta[:, state])) ** 2
        spread[:, state] = np.maximum((weight * error).sum(1) / np.maximum(weight.sum(1), 1e-300), least)
    return Chain(beta, spread, np.clip(stay, STUCK, 1 - STUCK))


def _fitted(x: Cube, beta: Matrix) -> Matrix:
    return np.asarray((x @ beta[..., None])[..., 0], np.float64)
