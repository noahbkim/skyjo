import numpy as np
from poc.generation import generate
from poc.state import pack
from test_search import StableEvaluator

from skyjo.engine import game as sj
from skyjo.experiments.contestants import ContestantConfig, PreparedContestant
from skyjo.experiments.generation import _game_steps
from skyjo.search.batching import evaluate_concurrently
from skyjo.search.configuration import SearchConfig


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


def test_full_game_recording_and_refilled_slots_match_reference():
    config = SearchConfig(
        c_puct=1.0,
        fpu_reduction=0.1,
        dirichlet_epsilon=0.25,
        group_root_noise=False,
        target_strategy="visits",
    )
    prepared = PreparedContestant(
        ContestantConfig(iterations=32, temperature=0.25, search=config),
        StableEvaluator(),
    )
    expected = evaluate_concurrently(
        (_game_steps(prepared, 2, 123, i, None, 0, 1.0) for i in range(5)), 3
    )
    actual, _ = generate(
        StableInference(),
        games=5,
        concurrency=3,
        iterations=32,
        config=config,
        seed=123,
    )
    for old, new in zip(expected, actual, strict=True):
        assert (old.global_game_index, old.play_seed, old.result.final_scores) == (
            new.global_game_index,
            new.play_seed,
            new.result.final_scores,
        )
        for a, b in zip(old.result.rounds, new.result.rounds, strict=True):
            assert (a.round_scores, a.cumulative_scores, a.ending_player) == (
                b.round_scores,
                b.cumulative_scores,
                b.ending_player,
            )
            for x, y in zip(a.history, b.history, strict=True):
                np.testing.assert_array_equal(pack(x.state), pack(y.state))
                assert x.action == y.action
                np.testing.assert_array_equal(
                    x.action_probabilities, y.action_probabilities
                )
                np.testing.assert_array_equal(x.training_policy, y.training_policy)
