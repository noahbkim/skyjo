"""Conserved final-turn boards and an independent engine oracle."""

import dataclasses
from unittest.mock import patch

import numpy as np

from skyjo.engine import game

H = 13
CLEARED = 14
ACTOR = [[4, 3, 2, H], [-1, 3, 4, -1], [0, 5, 2, -1]]
OPPONENT = [[1, 0, 4, 2], [0, -2, 0, 2], [1, 2, 3, 1]]
AUDIT_COUNTS = [4, 7, 11, 6, 5, 6, 6, 8, 8, 5, 5, 7, 6, 7, 7]


def endgame_state(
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


def action_oracle(state, action):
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


def last_draw(scores):
    pool = np.zeros(15, dtype=int)
    pool[[4, 5, 14]] = [2, 1, 1]  # Two 2s, a 3 and a 12.
    state = endgame_state(counts=pool, prior=scores, phase=game.ACTION_DRAW_OR_TAKE)
    return dataclasses.replace(state, countdown=2)
