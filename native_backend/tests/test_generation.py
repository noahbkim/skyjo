import numpy as np
from native_helpers import StableEvaluator, StableInference

from native_backend.poc.generation import generate
from native_backend.poc.state import pack
from skyjo.experiments.contestants import ContestantConfig, PreparedContestant
from skyjo.experiments.generation import _game_steps
from skyjo.search.batching import evaluate_concurrently
from skyjo.search.configuration import SearchConfig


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
