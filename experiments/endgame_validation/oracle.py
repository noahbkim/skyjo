"""Integer outcome counts under the public information at the decision."""

from functools import cache
from math import perm

import numpy as np

from experiments.skyjo_auxiliary.endings import (
    charged_scores_for_assignments,
    is_final_placement,
)
from skyjo.engine import game

MAX_HIDDEN = 3


@cache
def _rank_grid(hidden):
    if not hidden:
        return np.empty((1, 0), dtype=np.int16)
    return np.indices((game.CARD_SIZE,) * hidden, dtype=np.int16).reshape(hidden, -1).T


def placement_distribution(state):
    """Assignment multiplicities and charged points by assignment and legal move."""
    if not is_final_placement(state):
        raise ValueError("Expected a public final placement in a two-player game")
    board = game.get_table(state).argmax(axis=-1).astype(np.int16)
    hidden = int(np.count_nonzero(board == game.FINGER_HIDDEN))
    pool = int(state.deck.sum())
    if hidden > MAX_HIDDEN or pool < hidden:
        raise ValueError("Too many hidden cards or a reveal may require recycling")
    ranks = _rank_grid(hidden)
    weights = np.ones(len(ranks), dtype=np.int64)
    for i, rank in enumerate(ranks.T):
        used = np.count_nonzero(ranks[:, :i] == rank[:, None], axis=1)
        weights *= np.maximum(state.deck[rank] - used, 0)
    possible = weights > 0
    weights = weights[possible]
    legal = np.flatnonzero(game.actions(state))
    actor, opponent = charged_scores_for_assignments(
        state, board, legal, ranks[possible]
    )
    if weights.sum() != perm(pool, hidden):
        raise ValueError("Incomplete distribution of hidden-card assignments")
    return weights, actor, opponent


def placement_counts(state):
    """Rows in legal action order, columns win, tie, loss, another round."""
    weights, actor, opponent = placement_distribution(state)
    totals = game.get_game_scores(state)
    ours, theirs = actor + totals[0], opponent + totals[1]
    ended = (ours >= 100) | (theirs >= 100)
    outcomes = [
        ended & (ours < theirs),
        ended & (ours == theirs),
        ended & (ours > theirs),
        ~ended,
    ]
    counts = np.column_stack([weights @ event for event in outcomes])
    if not np.all(counts.sum(axis=1) == weights.sum()):
        raise ValueError("Incomplete distribution of hidden-card assignments")
    return counts


def credit_units(counts):
    """Twice the total full-game win credit in a row of equally likely outcomes."""
    return 2 * counts[..., 0] + counts[..., 1]


def draw_take_counts(state):
    """Optimal public placement after TAKE or after seeing the rank from DRAW.

    Return None if a branch can continue the match or require recycling.
    Equally good follow-ups use the lowest legal action index for W/T/L reporting.
    """
    if (
        state.players != 2
        or state.countdown != 2
        or state.pending_card is not None
        or game.get_action(state) != game.ACTION_DRAW_OR_TAKE
    ):
        raise ValueError("Expected the last player's public draw-or-take decision")
    pool = int(state.deck.sum())
    hidden = int(game.get_table(state)[..., game.FINGER_HIDDEN].sum())
    if hidden > MAX_HIDDEN or pool <= hidden:
        return None
    take = placement_counts(game.take(state))
    if take[:, 3].any():
        return None
    take_best = take[np.argmax(credit_units(take))] * (pool - hidden)
    draw_best = np.zeros(4, dtype=np.int64)
    for rank in np.flatnonzero(state.deck):
        drawn = game.draw(game.preordain(state, int(rank)))
        choices = placement_counts(drawn)
        if choices[:, 3].any():
            return None
        draw_best += int(state.deck[rank]) * choices[np.argmax(credit_units(choices))]
    counts = np.stack((draw_best, take_best))
    if not np.all(counts.sum(axis=1) == perm(pool, hidden + 1)):
        raise ValueError("Incomplete draw-or-take distribution")
    return counts
