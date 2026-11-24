"""Protect continuation semantics and the paired experiment's label isolation."""

from dataclasses import replace

import numpy as np
from skyjo.engine import game as sj
from skyjo.experiments.contestants import ContestantConfig, PreparedContestant
from skyjo.experiments.generation import _game_steps
from skyjo.search.batching import evaluate_concurrently
from skyjo.search.configuration import SearchConfig
from test_boundaries import board_state
from test_generation import StableInference
from test_search import StableEvaluator

from poc.branch_refit import training_batch
from poc.generation import generate
from poc.state import pack


def test_saved_state_continuations_match_reference_across_rounds_and_seats():
    states = []
    for scores in (0, 99):
        state = board_state(
            ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)),
            phase=sj.ACTION_REPLACE,
            countdown=1,
        )
        state.game[34:36] = scores
        states.append(replace(state, turn=state.turn + 1))
    originals = [pack(s) for s in states]
    config = SearchConfig(target_strategy="visits", dirichlet_epsilon=0.25)
    prepared = PreparedContestant(
        ContestantConfig(iterations=16, temperature=0.25, search=config),
        StableEvaluator(),
    )
    expected = evaluate_concurrently(
        (
            _game_steps(prepared, 2, 153, 21 + i, lambda rng, s=s: s, 0, 1.0)
            for i, s in enumerate(states)
        ),
        2,
    )
    for concurrency in (1, 2):
        actual, _ = generate(
            StableInference(),
            games=2,
            concurrency=concurrency,
            iterations=16,
            config=config,
            seed=153,
            first_index=21,
            start_states=states,
        )
        assert len(actual[0].result.rounds) > 1
        assert len(actual[1].result.rounds) == 1
        for a, b in zip(expected, actual, strict=True):
            assert (a.play_seed, a.result.final_scores, a.result.winners) == (
                b.play_seed,
                b.result.final_scores,
                b.result.winners,
            )
            for ra, rb in zip(a.result.rounds, b.result.rounds, strict=True):
                for ea, eb in zip(ra.history, rb.history, strict=True):
                    np.testing.assert_array_equal(pack(ea.state), pack(eb.state))
                    assert ea.action == eb.action
                    np.testing.assert_array_equal(
                        ea.training_policy, eb.training_policy
                    )
    for state, original in zip(states, originals, strict=True):
        np.testing.assert_array_equal(pack(state), original)


def test_paired_targets_change_only_full_game_value():
    panel = {
        name: np.ones((2, 1), np.float32)
        for name in ("spatial_inputs", "non_spatial_inputs", "action_masks")
    }
    outcomes = {
        "value": np.array(
            [[[1, 0], [0, 1], [1, 0], [1, 0]], [[0, 1], [0.5, 0.5], [0, 1], [0.5, 0.5]]]
        ),
        "policy": np.arange(16).reshape(2, 4, 2),
        "round_raw_score": np.arange(16).reshape(2, 4, 2) / 144,
        "round_doubled": np.zeros((2, 4, 2)),
    }
    single = training_batch(panel, outcomes, single=1)
    mean = training_batch(panel, outcomes, single=None)
    np.testing.assert_array_equal(single.targets["value"], [[0, 1], [0.5, 0.5]])
    np.testing.assert_array_equal(mean.targets["value"], [[0.75, 0.25], [0.25, 0.75]])
    for name in ("policy", "round_raw_score", "round_doubled"):
        np.testing.assert_array_equal(single.targets[name], mean.targets[name])
    np.testing.assert_array_equal(single.spatial_inputs, mean.spatial_inputs)
