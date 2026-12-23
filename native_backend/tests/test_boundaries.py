"""Compare rare native rule and search boundaries with the Python engine."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from poc import _native
from poc.inference import cached_boundary
from poc.search import make_batch, search
from poc.state import pack
from test_action_symmetry import RECYCLING_BOARD, board_state, with_slack
from test_generation import StableInference
from test_mcts_symmetry import FixedEvaluator
from test_search import StableEvaluator

from skyjo.engine import game as sj
from skyjo.learning.boundary_inference import predict_completed_rounds
from skyjo.learning.boundary_value import BoundaryValueModel
from skyjo.learning.score_surface import SmoothScoreSurface, StarterScoreSurface
from skyjo.search.configuration import SearchConfig
from skyjo.search.runner import search as reference_search


@pytest.fixture
def score_head():
    model = BoundaryValueModel("logistic", 2)
    with torch.no_grad():
        model.network.weight.copy_(torch.tensor([[-2.0, 1.0], [2.0, -1.0]]))
        model.network.bias.copy_(torch.tensor([0.3, -0.3]))
    return model.eval()


@pytest.mark.parametrize("actor", [0, 1])
def test_native_predeal_head_observes_only_fixed_scores_and_starter(score_head, actor):
    boards = [
        ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)),
        ((1, 0, 2, 3), (2, 1, 3, 4), (3, 2, 4, 5)),
    ]
    keys = []
    cached = cached_boundary(score_head)

    def boundary(*key):
        keys.append(key)
        return cached(*key)

    for board in boards:
        state = replace(
            board_state(board, phase=sj.ACTION_REPLACE, countdown=1), turn=actor
        )
        state.game[34:36] = [-3, 6]
        result = search(
            state,
            StableEvaluator(),
            1,
            SearchConfig(dirichlet_epsilon=0),
            np.random.default_rng(7),
            boundary=boundary,
        )
        action = int(result["visits"].argmax())
        completed = sj.apply_action(state, action, rng=np.random.default_rng(8))
        assert keys[-1] == (*sj.get_fixed_perspective_game_scores(completed), 1 - actor)
        np.testing.assert_allclose(
            result["values"][action],
            predict_completed_rounds(score_head, [completed])[0],
        )
    assert keys[0] == keys[1]
    assert cached.cache_info().hits == 1


@pytest.mark.parametrize("actor", [0, 1])
@pytest.mark.parametrize("samples", [1, 10])
def test_native_samples_mixed_settlements_and_uses_exact_terminal_credit(
    score_head, actor, samples
):
    board = (("H", "X", "X", "X"), (1, "X", "X", "X"), (2, "X", "X", "X"))
    state = replace(
        board_state(board, phase=sj.ACTION_REPLACE, countdown=1), turn=actor
    )
    state.game[34:36] = 88
    config = SearchConfig(
        dirichlet_epsilon=0,
        target_strategy="visits",
        settlement_samples_per_visit=samples,
    )
    expected_keys, observed_keys, terminals = [], [], []
    cached = cached_boundary(score_head)

    class ReferenceBoundary:
        fixed_settlement_value = True

        def evaluate(self, states, rng):
            for ending in states:
                if sj.get_game_over(ending):
                    terminals.append(
                        tuple(sj.get_fixed_perspective_game_scores(ending))
                    )
                else:
                    expected_keys.append(
                        (
                            *sj.get_fixed_perspective_game_scores(ending),
                            sj.get_player(ending),
                        )
                    )
            return predict_completed_rounds(score_head, states)

    def native_boundary(*key):
        observed_keys.append(key)
        return cached(*key)

    a, b = np.random.default_rng(31), np.random.default_rng(31)
    expected = reference_search(
        state,
        StableEvaluator(),
        512,
        config=config,
        boundary_evaluator=ReferenceBoundary(),
        rng=a,
    )
    actual = search(state, StableEvaluator(), 512, config, b, boundary=native_boundary)
    assert expected_keys == observed_keys
    assert len(set(observed_keys)) > 1
    assert terminals and len(terminals) + len(observed_keys) == 512 * samples
    assert a.bit_generator.state == b.bit_generator.state
    reps = list(expected.summary.actions)
    np.testing.assert_array_equal(actual["visits"][reps], expected.summary.visits)
    np.testing.assert_allclose(
        actual["values"][reps], expected.summary.values, atol=1e-7
    )


@pytest.mark.parametrize("samples", [1, 10])
def test_multisample_reuses_only_deterministic_score_settlements(score_head, samples):
    board = ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5))
    state = board_state(board, phase=sj.ACTION_REPLACE, countdown=1)
    config = SearchConfig(settlement_samples_per_visit=samples)
    head = cached_boundary(score_head)
    result = search(
        state, StableEvaluator(), 128, config, np.random.default_rng(19), boundary=head
    )
    info = head.cache_info()
    calls = info.hits + info.misses
    assert result["visits"].sum() == 128
    assert calls == (128 if samples == 1 else np.count_nonzero(result["visits"]))


@pytest.mark.parametrize("actor", [0, 1])
@pytest.mark.parametrize(
    "curve",
    [
        SmoothScoreSurface((0.8, 1.1, 1.4, 2.0, 0.09)),
        StarterScoreSurface((0.8, 1.1, 1.4, 2.0, 0.01, 0.08, 0.1, 0.2)),
    ],
)
def test_native_score_curve_preserves_mixed_settlement_credit_and_draws(actor, curve):
    board = (("H", "X", "X", "X"), (1, "X", "X", "X"), (2, "X", "X", "X"))
    state = replace(
        board_state(board, phase=sj.ACTION_REPLACE, countdown=1), turn=actor
    )
    state.game[34:36] = 88
    config = SearchConfig(dirichlet_epsilon=0, settlement_samples_per_visit=100)
    boundary = cached_boundary(curve)
    continuing = []

    def reference(score0, score1, starter):
        continuing.append(starter)
        return curve.fixed_seat_values([[score0, score1]], np.array([starter]))[0]

    a, b = np.random.default_rng(31), np.random.default_rng(31)
    expected = search(state, StableEvaluator(), 12, config, a, boundary=reference)
    actual = search(state, StableEvaluator(), 12, config, b, boundary=boundary)
    assert 0 < len(continuing) < 12 * 100
    assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_array_equal(actual["visits"], expected["visits"])
    np.testing.assert_allclose(actual["values"], expected["values"], atol=1e-7)


def test_native_multisample_requires_a_boundary_head_on_every_root():
    state = pack(board_state())
    batch = make_batch(1, SearchConfig(settlement_samples_per_visit=10), 2)
    batch.set(0, state, np.random.default_rng(1), lambda *key: (0.5, 0.5))
    with pytest.raises(ValueError, match="requires a score boundary evaluator"):
        batch.set(0, state, np.random.default_rng(2))


@pytest.mark.parametrize("invalid", [0, -1, True, 10.0, 2**64])
def test_per_root_sample_count_rejects_invalid_overrides(invalid):
    batch = make_batch(1, SearchConfig(), 2)
    with pytest.raises(ValueError, match="positive integer"):
        batch.set(0, pack(board_state()), np.random.default_rng(1), None, invalid)
    with pytest.raises(ValueError, match="requires a score boundary evaluator"):
        batch.set(0, pack(board_state()), np.random.default_rng(2), None, 10)


def test_per_root_sampling_matches_independent_trees(score_head):
    board = (("H", "X", "X", "X"), (1, "X", "X", "X"), (2, "X", "X", "X"))
    state = board_state(board, phase=sj.ACTION_REPLACE, countdown=1)
    config = SearchConfig(settlement_samples_per_visit=10)
    batch = make_batch(2, config, 32)
    heads = [cached_boundary(score_head) for _ in range(2)]
    generators = [np.random.default_rng(3) for _ in range(2)]
    for slot, override in enumerate([1, None]):
        batch.set(slot, pack(state), generators[slot], heads[slot], override)
    while len(batch.done()) != 2:
        inputs = batch.advance()
        if len(inputs[0]):
            batch.submit(*StableInference()(*inputs))
    for slot, samples in enumerate([1, 10]):
        info = heads[slot].cache_info()
        assert info.hits + info.misses == 32 * samples
        independent_rng = np.random.default_rng(3)
        single = search(
            state,
            StableEvaluator(),
            32,
            replace(config, settlement_samples_per_visit=samples),
            independent_rng,
            boundary=cached_boundary(score_head),
        )
        np.testing.assert_array_equal(single["visits"], batch.result(slot)["visits"])
        np.testing.assert_array_equal(single["values"], batch.result(slot)["values"])
        assert (
            independent_rng.bit_generator.state == generators[slot].bit_generator.state
        )


@pytest.mark.parametrize("actor", [0, 1])
@pytest.mark.parametrize(
    "totals,credits",
    [((100, 100), (0.5, 0.5)), ((99, 100), (1.0, 0.0)), ((100, 99), (0.0, 1.0))],
)
def test_game_ending_settlement_bypasses_boundary_head(actor, totals, credits):
    board = ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5))
    state = replace(
        board_state(board, phase=sj.ACTION_REPLACE, countdown=1), turn=actor
    )
    # StableEvaluator prefers the last legal action on this asymmetric board.
    action = int(sj.get_actions(state)[-1])
    ending = sj.apply_action(state, action, rng=np.random.default_rng(1))
    prior = np.asarray(totals) - sj.get_fixed_perspective_game_scores(ending)
    state.game[34:36] = np.roll(prior, -actor)
    result = search(
        state,
        StableEvaluator(),
        1,
        SearchConfig(dirichlet_epsilon=0),
        np.random.default_rng(7),
        boundary=lambda *_: pytest.fail("terminal settlement queried head"),
    )
    assert result["visits"][action] == 1
    np.testing.assert_array_equal(result["values"][action], credits)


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
