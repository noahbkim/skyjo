"""Deterministic predictions and positions for native parity checks."""

import numpy as np

from skyjo.engine import game as sj
from skyjo.search.evaluator import Prediction


class StableEvaluator:
    """Batch-independent, nonuniform predictions derived from visible state."""

    def evaluate(self, states):
        result = []
        for state in states:
            difference = (
                sj.get_score(state, 1)
                - sj.get_score(state, 0)
                + 0.4 * (state.game[35] - state.game[34])
            )
            v = 0.5 + 0.4 * np.tanh(difference / 60)
            value = np.roll(np.array([v, 1 - v], np.float32), state.turn % 2)
            policy = sj.actions(state).astype(np.float32) * np.linspace(
                1, 2, 28, dtype=np.float32
            )
            policy /= policy.sum()
            result.append(Prediction(value, policy))
        return result


def positions():
    rng = np.random.default_rng(839)
    state = sj.start_round(sj.new(players=2, rng=rng), rng=rng)
    found = []
    while len(found) < 24:
        if (
            state.turn % 9 == 0
            or state.countdown is not None
            or sj.get_action(state) == 0
        ):
            found.append(state)
        state = sj.apply_action(
            state, int(rng.choice(np.flatnonzero(sj.actions(state)))), rng=rng
        )
        if sj.get_round_over(state):
            state = (
                sj.start_round(sj.new(players=2, rng=rng), rng=rng)
                if sj.get_game_over(state)
                else sj.start_next_round(state, rng=rng)
            )
    return found


class StableInference:
    def __call__(self, spatial, nonspatial, masks):
        states = []
        for sp, ns in zip(spatial, nonspatial, strict=True):
            table = np.zeros((8, 3, 4, 17), np.int16)
            table[:2] = sp
            states.append(
                sj.Skyjo(
                    ns[:50].astype(np.int16),
                    table,
                    ns[50:65].astype(np.int16),
                    2,
                    int(ns[65]),
                    countdown=None if ns[66] < 0 else int(ns[66]),
                )
            )
        predictions = StableEvaluator().evaluate(states)
        return (
            np.stack(
                [
                    np.roll(p.value, s.turn % 2)
                    for p, s in zip(predictions, states, strict=True)
                ]
            ),
            np.stack([p.policy for p in predictions]),
        )
