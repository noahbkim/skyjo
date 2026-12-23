"""Checks of the action-conditioned public endgame labels against ordinary play."""

import dataclasses
from unittest.mock import patch

import numpy as np
import pytest

from skyjo.engine import game

from .endings import ending_targets, is_final_placement

H = 13
CLEARED = 14
ACTOR = [[4, 3, 2, H], [-1, 3, 4, -1], [0, 5, 2, -1]]
OPPONENT = [[1, 0, 4, 2], [0, -2, 0, 2], [1, 2, 3, 1]]
AUDIT_COUNTS = [4, 7, 11, 6, 5, 6, 6, 8, 8, 5, 5, 7, 6, 7, 7]


def _state(
    actor=ACTOR,
    opponent=OPPONENT,
    counts=AUDIT_COUNTS,
    prior=(88, 89),
    ages=(3, 8),
    phase=game.ACTION_FLIP_OR_REPLACE,
    turn=51,
):
    """A conserved public board, using actual card values and explicit unseen counts."""
    state = dataclasses.replace(game.new(players=2, top=3), turn=turn, countdown=1)
    state.game.fill(0)
    state.game[game.GAME_ACTION + phase] = 1
    state.game[game.GAME_TOP + 3] = 1  # visible 1
    state.game[game.GAME_SCORES : game.GAME_SCORES + 2] = prior
    state.game[game.GAME_LAST_REVEALED_TURNS : game.GAME_LAST_REVEALED_TURNS + 2] = (
        turn - np.array(ages)
    )
    state.table[:2] = np.eye(game.FINGER_SIZE, dtype=np.int16)[
        np.array([actor, opponent]) + 2
    ]
    state.deck[:] = counts
    discards = (
        np.array(game.CARD_COUNTS)
        - state.deck
        - state.game[:15]
        - state.table[..., :15].sum(axis=(0, 1, 2))
    )
    assert discards.min() >= 0
    state.game[game.GAME_DISCARDS : game.GAME_DISCARDS + 15] = discards
    game.validate(state)
    return state


def _oracle(state, action):
    """Branch at each draw actually requested by apply_action, including recycled piles."""

    class NextDraw(Exception):
        pass

    def resolve(prefix):
        draws = iter(prefix)

        def choose_card(deck, rng):
            card = next(draws, None)
            if card is None:
                raise NextDraw(deck.copy())
            assert deck[card] > 0
            return card

        with patch.object(game, "_choose_card", choose_card):
            try:
                after = game.apply_action(state, action)
            except NextDraw as pending:
                counts = pending.args[0]
                return sum(
                    resolve((*prefix, int(r))) * counts[r] / counts.sum()
                    for r in np.flatnonzero(counts)
                )
        assert game.get_round_over(after)
        game.validate(after)
        fixed = game.get_player(state)
        scores = game.get_fixed_perspective_round_scores(after)
        total = game.get_fixed_perspective_game_scores(after)
        diff = int(scores[1 - fixed]) - int(scores[fixed])
        game_result = np.zeros(4)
        if game.get_game_over(after):
            game_result[
                0
                if total[fixed] < total[1 - fixed]
                else 2
                if total[fixed] > total[1 - fixed]
                else 1
            ] = 1
        else:
            game_result[3] = 1
        return np.r_[diff > 0, diff == 0, diff < 0, diff / 144, game_result]

    return resolve(())


def test_historical_one_hidden_case_negative_clear_and_finisher_doubling():
    # Archived CP37 audit row 63695 has exactly four winning draws for action 25.
    state = _state()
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
    continued, _ = ending_targets(_state(prior=(0, 0)), seed=99)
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
    state = _state(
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
            values[move], _oracle(state, int(move)), atol=0.18 if recycle else 1e-7
        )


def test_mc_is_repeatable_and_pairs_hidden_assignments_across_moves():
    actor = np.array(ACTOR)
    actor[0, :2] = H
    state = _state(actor=actor)
    values, exact = ending_targets(state, seed=118)
    assert not exact
    np.testing.assert_array_equal(values, ending_targets(state, seed=118)[0])
    assert not np.array_equal(values, ending_targets(state, seed=73)[0])
    np.testing.assert_array_equal(values[[4, 5, 7]], np.tile(values[4], (3, 1)))
    valid = game.actions(state).astype(bool)
    np.testing.assert_allclose(values[valid, :3].sum(1), 1)
    np.testing.assert_allclose(values[valid, 4:].sum(1), 1)
    high, high_exact = ending_targets(_state(), seed=1, samples=100, force_sample=True)
    assert not high_exact and abs(high[25, 4] - 4 / 98) < 0.05


def test_rejects_nonfinal_decisions_and_nonpublic_states():
    state = _state()
    for s in [dataclasses.replace(state, countdown=None), game.preordain(state, 1)]:
        assert not is_final_placement(s)
        with pytest.raises(ValueError, match="public"):
            ending_targets(s, seed=1)
