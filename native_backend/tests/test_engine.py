"""Compare native state transitions with the Python rules engine."""

import numpy as np
import pytest

from native_backend.poc import _native
from native_backend.poc.state import pack, unpack
from skyjo.engine import game as sj
from skyjo.search.symmetry import ActionGroups


@pytest.mark.parametrize("n", [2, 3, 7, 15, 28])
def test_bounded_rng_preserves_numpy_stream(n):
    a, b = np.random.default_rng(17), np.random.default_rng(17)
    np.testing.assert_array_equal(
        _native.integers(a, n, 1000), b.integers(n, size=1000)
    )
    assert a.bit_generator.state == b.bit_generator.state


@pytest.mark.parametrize("seed", range(12))
def test_complete_games_match_reference_states_and_rng(seed):
    a, b = np.random.default_rng(seed), np.random.default_rng(seed)
    actions = np.random.default_rng(seed + 100)
    state = sj.start_round(sj.new(players=2, rng=a), rng=a)
    compact = _native.fresh(b)
    decisions = 0
    while True:
        np.testing.assert_array_equal(compact, pack(state))
        assert a.bit_generator.state == b.bit_generator.state
        mask, scores, totals, over = _native.inspect(compact)
        np.testing.assert_array_equal(mask, sj.actions(state))
        np.testing.assert_array_equal(scores, sj.get_round_scores(state))
        np.testing.assert_array_equal(totals, sj.get_game_scores(state))
        assert over == sj.get_game_over(state)
        if sj.get_round_over(state):
            if over:
                break
            state = sj.start_next_round(state, rng=a)
            compact = _native.next_round(compact, b)
            continue
        groups = ActionGroups.from_state(state)
        expected = np.full(28, -1)
        for i, group in enumerate(groups.members):
            expected[list(group)] = i
        np.testing.assert_array_equal(_native.groups(compact, True), expected)
        action = int(actions.choice(np.flatnonzero(mask)))
        state = sj.apply_action(state, action, rng=a)
        compact = _native.apply(compact, action, b)
        decisions += 1
        assert decisions < 10000
    np.testing.assert_array_equal(pack(unpack(compact)), compact)
