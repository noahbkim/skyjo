"""Action-conditional targets for the public, two-player final placement of a round."""

import numpy as np

from skyjo.engine import game


def is_final_placement(state):
    return (
        state.players == 2
        and state.countdown == 1
        and state.pending_card is None
        and game.get_action(state) in (game.ACTION_FLIP_OR_REPLACE, game.ACTION_REPLACE)
    )


def _outcomes(actor, opponent, totals):
    margin = opponent - actor
    final_margin = margin + totals[1] - totals[0]
    ended = (actor + totals[0] >= 100) | (opponent + totals[1] >= 100)
    return np.stack(
        (
            margin > 0,
            margin == 0,
            margin < 0,
            margin / 144.0,
            ended & (final_margin > 0),
            ended & (final_margin == 0),
            ended & (final_margin < 0),
            ~ended,
        ),
        axis=-1,
    )


def _rank_scenarios(counts, hidden, exact, seed, samples):
    """Assign unseen ranks to fixed board slots, without replacement, shared across moves."""
    if hidden == 0:
        return np.empty((1, 0), dtype=int), np.ones(1)
    if exact:
        if hidden == 1:
            ranks = np.flatnonzero(counts)
            weights = counts[ranks]
            return ranks[:, None], weights / weights.sum()
        pair_counts = np.outer(counts, counts) - np.diag(counts)
        first, second = np.nonzero(pair_counts)
        weights = pair_counts[first, second]
        return np.column_stack((first, second)), weights / weights.sum()
    rng = np.random.default_rng(seed)
    remaining = np.broadcast_to(counts, (samples, len(counts))).copy()
    draws = np.empty((samples, hidden), dtype=int)
    pool = counts.sum()
    for i in range(hidden):
        tickets = rng.integers(pool - i, size=samples)
        ranks = (remaining.cumsum(axis=1) <= tickets[:, None]).sum(axis=1)
        draws[:, i] = ranks
        remaining[np.arange(samples), ranks] -= 1
    return draws, np.full(samples, 1.0 / samples)


def _column_points(cards):
    # Shape (scenarios, 3 rows, columns). Three equal negative cards also clear.
    return np.where(np.all(cards == cards[:, :1], axis=1), 0, cards.sum(axis=1))


def charged_scores_for_assignments(state, board, legal, draws):
    """Settle all legal placements for each ordered assignment of hidden ranks."""
    scenarios = np.broadcast_to(board, (len(draws), *board.shape)).copy()
    scenarios[:, board == game.FINGER_HIDDEN] = draws
    scenarios -= (
        2  # -2..12 are ranks; an already cleared column has three equal markers.
    )
    actor = scenarios[:, 0]
    actor_columns = _column_points(actor)
    opponent_raw = _column_points(scenarios[:, 1]).sum(axis=1)[:, None]
    actor_raw = np.broadcast_to(
        actor_columns.sum(axis=1)[:, None], (len(draws), len(legal))
    ).copy()

    # A flip simply exposes one assigned card early. Replacing changes exactly one column,
    # even when the replaced card's unknown rank was drawn and discarded.
    replace = legal >= game.MASK_REPLACE
    rows, cols = np.divmod(legal[replace] - game.MASK_REPLACE, game.COLUMN_COUNT)
    replaced_columns = actor[:, :, cols].copy()
    replaced_columns[:, rows, np.arange(len(cols))] = game.get_top(state) - 2
    actor_raw[:, replace] += _column_points(replaced_columns) - actor_columns[:, cols]
    revealed = ~replace
    revealed[replace] = board[0, rows, cols] == game.FINGER_HIDDEN

    # Placement rotates to the opponent, the round ender. Automatic final reveals do
    # not update either progress clock. The ender compares the original raw totals.
    stalled = (
        state.turn + 1 - game.get_last_revealed_turns(state).astype(int)
    ) // 2 > game.NO_PROGRESS_TURN_THRESHOLD
    actor_charged = actor_raw * (1 + (stalled[0] & ~revealed))
    opponent_charged = opponent_raw * (1 + (stalled[1] | (opponent_raw >= actor_raw)))
    return actor_charged, opponent_charged


def _unrecycled_targets(state, board, legal, hidden, exact, seed, samples):
    draws, weights = _rank_scenarios(
        state.deck.astype(np.int64), hidden, exact, seed, samples
    )
    actor_charged, opponent_charged = charged_scores_for_assignments(
        state, board, legal, draws
    )
    channels = _outcomes(actor_charged, opponent_charged, game.get_game_scores(state))
    return np.einsum("s,sac->ac", weights, channels)


def ending_targets(state, *, seed, samples=32, force_sample=False):
    """Return (float32[28, 8], exact). Illegal move rows are zero.

    From the acting seat, channels are round win/tie/loss, expected charged point
    advantage divided by 144, and full-game win/tie/loss/continues on this move.
    Integrate up to two hidden cards exactly when the remaining pool covers all reveals.
    Sample larger or recycle-dependent endings with shared randomness across legal moves. Pass force_sample=True on exact cases to measure Monte Carlo error.
    """
    if not is_final_placement(state):
        raise ValueError("Expected a public two-player final placement (countdown 1)")
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    board = game.get_table(state).argmax(axis=-1).astype(np.int16)
    hidden = np.count_nonzero(board == game.FINGER_HIDDEN)
    legal = np.flatnonzero(game.actions(state))
    can_draw_without_recycling = bool(state.deck.sum() >= hidden)
    exact = bool(can_draw_without_recycling and hidden <= 2 and not force_sample)
    result = np.zeros((game.MASK_SIZE, 8), dtype=np.float32)
    if can_draw_without_recycling:
        result[legal] = _unrecycled_targets(
            state, board, legal, hidden, exact, seed, samples
        )
    else:
        # If recycling depends on the move, the engine keeps each branch's discard pile
        # and top card. Reset the local stream to couple the legal moves' chance draws.
        totals = game.get_game_scores(state)
        for action in legal:
            rng = np.random.default_rng(seed)
            scores = np.array(
                [
                    game.get_round_scores(
                        game.apply_action(state, int(action), rng=rng)
                    )
                    for _ in range(samples)
                ]
            )
            result[action] = _outcomes(scores[:, 1], scores[:, 0], totals).mean(axis=0)
    return result, exact
