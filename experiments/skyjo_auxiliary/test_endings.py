"""Checks of the action-conditioned public endgame labels against ordinary play."""

import dataclasses

import numpy as np
import pytest
from endgame_helpers import (
    ACTOR,
    AUDIT_COUNTS,
    CLEARED,
    H,
    action_oracle,
    endgame_state,
)

from skyjo.engine import game

from .endings import ending_targets, is_final_placement


def test_historical_one_hidden_case_negative_clear_and_finisher_doubling():
    # Archived CP37 audit row 63695 has exactly four winning draws for action 25.
    state = endgame_state()
    targets, exact = ending_targets(state, seed=8)
    valid = game.actions(state).astype(bool)
    assert exact and targets.shape == (28, 8) and targets.dtype == np.float32
    assert not targets[~valid].any()
    np.testing.assert_allclose(targets[valid, :3].sum(1), 1)
    np.testing.assert_allclose(targets[valid, 4:].sum(1), 1)
    assert not targets[:, 7].any()
    wins = np.zeros(28)
    wins[25] = 4 / 98
    ties = np.zeros(28)
    ties[[16, 22]] = 4 / 98
    np.testing.assert_allclose(targets[:, 4], wins)
    np.testing.assert_allclose(targets[:, 5], ties)
    # The -1 draw clears [-1,-1,-1], raising the actor’s raw score by three.
    raw = 16 + np.arange(-2, 13)
    raw[1] += 3
    opponent = np.where(raw <= 14, 28, 14)
    np.testing.assert_allclose(
        targets[25, 3], np.average(opponent - raw, weights=AUDIT_COUNTS) / 144
    )
    continued, _ = ending_targets(endgame_state(prior=(0, 0)), seed=99)
    np.testing.assert_array_equal(targets[:, :4], continued[:, :4])
    np.testing.assert_array_equal(continued[:, 7], valid)


@pytest.mark.parametrize(
    ("recycle", "turn", "phase"),
    [(False, 50, game.ACTION_FLIP_OR_REPLACE), (True, 51, game.ACTION_REPLACE)],
)
def test_two_hidden_marginalizes_every_move_and_samples_if_recycling(
    recycle, turn, phase
):
    actor = np.array(ACTOR)
    actor[0, 0] = H
    actor[:, 2] = CLEARED
    counts = np.zeros(15, int)
    if recycle:
        counts[1] = 1
    else:
        counts[[0, 1, 3]] = [1, 2, 2]
    state = endgame_state(
        actor=actor,
        counts=counts,
        turn=turn,
        phase=phase,
        ages=(43, 42),
        prior=(93, 72),
    )
    values, exact = ending_targets(state, seed=7)
    assert exact == (not recycle)
    if recycle:
        np.testing.assert_array_equal(
            values, ending_targets(state, seed=7, samples=32)[0]
        )
        # The same 32 uniform draw sequences are reused across moves on recycle-dependent paths.
        # Compare with an independent enumeration of the conditional chance tree.
    for move in np.flatnonzero(game.actions(state)):
        np.testing.assert_allclose(
            values[move],
            action_oracle(state, int(move)),
            atol=0.18 if recycle else 1e-7,
        )


def test_mc_is_repeatable_and_pairs_hidden_assignments_across_moves():
    actor = np.array(ACTOR)
    actor[0, :2] = H
    state = endgame_state(actor=actor)
    values, exact = ending_targets(state, seed=118)
    assert not exact
    np.testing.assert_array_equal(values, ending_targets(state, seed=118)[0])
    assert not np.array_equal(values, ending_targets(state, seed=73)[0])
    np.testing.assert_array_equal(values[[4, 5, 7]], np.tile(values[4], (3, 1)))
    valid = game.actions(state).astype(bool)
    np.testing.assert_allclose(values[valid, :3].sum(1), 1)
    np.testing.assert_allclose(values[valid, 4:].sum(1), 1)
    high, high_exact = ending_targets(
        endgame_state(), seed=1, samples=100, force_sample=True
    )
    assert not high_exact and abs(high[25, 4] - 4 / 98) < 0.05


def test_rejects_nonfinal_decisions_and_nonpublic_states():
    state = endgame_state()
    for s in [dataclasses.replace(state, countdown=None), game.preordain(state, 1)]:
        assert not is_final_placement(s)
        with pytest.raises(ValueError, match="public"):
            ending_targets(s, seed=1)
