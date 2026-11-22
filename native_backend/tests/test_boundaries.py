"""Rare rule/search boundaries borrowed from the reference's conserved fixtures."""

import sys
from pathlib import Path

import numpy as np
import pytest
from skyjo.engine import game as sj
from skyjo.search.configuration import SearchConfig
from skyjo.search.runner import search as reference_search

sys.path.append(str(Path(__file__).resolve().parents[1] / "reference/tests"))
from test_action_symmetry import RECYCLING_BOARD, board_state, with_slack
from test_mcts_symmetry import FixedEvaluator
from test_search import StableEvaluator

from poc import _native
from poc.search import make_batch, search
from poc.state import pack


def compare_search(state, config, budget, evaluator, seed=4):
    a, b = np.random.default_rng(seed), np.random.default_rng(seed)
    expected = reference_search(state, evaluator, budget, config=config, rng=a)
    actual = search(state, evaluator, budget, config, b)
    reps = list(expected.summary.actions)
    np.testing.assert_array_equal(actual["visits"][reps], expected.summary.visits)
    np.testing.assert_allclose(
        actual["values"][reps], expected.summary.values, atol=1e-7
    )
    np.testing.assert_array_equal(actual["target"], expected.training_policy)
    assert a.bit_generator.state == b.bit_generator.state
    return actual


def test_deep_recycling_restarts_with_original_rng():
    board = (("H", 0, "X", "X"), (2, 2, "X", "X"), (3, 3, "X", "X"))
    state = with_slack(board_state(board, phase=sj.ACTION_DRAW_OR_TAKE), 2)
    # This stateless prediction forces the path to consume the remaining slack.
    actual = compare_search(
        state,
        SearchConfig(fpu_reduction=1, target_strategy="visits"),
        16,
        FixedEvaluator(force_draw_path=True),
    )
    assert actual["restarts"] == 1


@pytest.mark.parametrize("terminal", [False, True])
def test_deterministic_round_boundary_and_fresh_next_deal(terminal):
    state = board_state(
        ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)), phase=sj.ACTION_REPLACE, countdown=1
    )
    state.game[34:36] = 99 if terminal else 0
    compare_search(
        state, SearchConfig(target_strategy="visits"), 128, StableEvaluator()
    )


def test_final_reveals_recycle_and_preserve_input():
    state = board_state(
        RECYCLING_BOARD,
        phase=sj.ACTION_REPLACE,
        countdown=1,
        opponents_cleared=True,
        deck_counts={1: 2},
    )
    original = pack(state)
    for action in np.flatnonzero(sj.actions(state)):
        a, b = np.random.default_rng(832), np.random.default_rng(832)
        expected = sj.apply_action(state, int(action), rng=a)
        actual = _native.apply(original, int(action), b)
        np.testing.assert_array_equal(actual, pack(expected))
        assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_array_equal(original, pack(state))
    compare_search(state, SearchConfig(target_strategy="visits"), 32, StableEvaluator())


def test_no_progress_penalties_and_final_reveals_match():
    a, b = np.random.default_rng(21), np.random.default_rng(21)
    state = sj.start_round(sj.new(players=2, rng=a), rng=a)
    compact = _native.fresh(b)
    while not sj.get_round_over(state):
        phase = sj.get_action(state)
        action = (
            sj.MASK_FLIP_SECOND_RIGHT
            if phase == 0
            else sj.MASK_TAKE
            if phase == 1
            else sj.MASK_REPLACE
        )
        state = sj.apply_action(state, action, rng=a)
        compact = _native.apply(compact, action, b)
        np.testing.assert_array_equal(compact, pack(state))
        assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_array_equal(
        _native.inspect(compact)[1], sj.get_round_scores(state)
    )
    assert sj.get_round_score_components(state)[1].all()


def test_unsupported_search_is_explicitly_rejected():
    with pytest.raises(ValueError, match="after_state_evaluate_all_children"):
        make_batch(1, SearchConfig(after_state_evaluate_all_children=True), 32)
