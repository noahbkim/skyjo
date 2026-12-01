import numpy as np
import pytest
from poc.search import action_policy, search

from skyjo.engine import game as sj
from skyjo.search.configuration import SearchConfig
from skyjo.search.evaluator import Prediction
from skyjo.search.runner import search as reference_search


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


@pytest.mark.parametrize(
    "budget,noise,group_noise",
    [(32, 0.0, False), (128, 0.25, False), (512, 0.25, True)],
)
def test_search_matches_reference_statistics_policies_and_rng(
    budget, noise, group_noise
):
    config = SearchConfig(
        c_puct=1.0,
        fpu_reduction=0.1,
        dirichlet_epsilon=noise,
        group_root_noise=group_noise,
        target_strategy="visits",
    )
    evaluator = StableEvaluator()
    for i, state in enumerate(positions()):
        a, b = np.random.default_rng(i + 19), np.random.default_rng(i + 19)
        ref = reference_search(
            state, evaluator, budget, config=config, temperature=0.25, rng=a
        )
        fast = search(state, evaluator, budget, config, b)
        reps = list(ref.summary.actions)
        np.testing.assert_array_equal(
            fast["visits"][reps], ref.summary.visits, err_msg=f"position {i}"
        )
        np.testing.assert_allclose(
            fast["values"][reps], ref.summary.values, atol=1e-7, rtol=1e-7
        )
        np.testing.assert_allclose(
            fast["value"], ref.summary.state_value, atol=1e-7, rtol=1e-7
        )
        np.testing.assert_array_equal(fast["target"], ref.training_policy)
        np.testing.assert_array_equal(
            action_policy(fast, 0.25), ref.action_probabilities
        )
        assert a.bit_generator.state == b.bit_generator.state, i
