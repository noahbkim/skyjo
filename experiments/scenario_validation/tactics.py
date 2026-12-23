"""Natural opportunities and rank-matched counterfactuals on public boards."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from skyjo.engine import game

RANKS = range(1, 13)  # Face values. Internally all card indices start at -2.


def pairs(board):
    """Map each matching card index to every slot that would complete a column."""
    targets = defaultdict(list)
    for column, cards in enumerate(zip(*board, strict=True)):
        for row in range(game.ROW_COUNT):
            rank = cards[(row + 1) % 3]
            if rank < game.CARD_SIZE and rank == cards[(row + 2) % 3] != cards[row]:
                targets[int(rank)].append(row * game.COLUMN_COUNT + column)
    return targets


def opportunities(state):
    """Yield family, positive face value and the relevant replacement actions.

    Only count gifts made by exchanging a different visible card. A clear
    buries the outgoing card under the triplet, and a final response has no
    opponent reply. Require a distinct visible exchange that gives no clear.
    """
    phase = game.get_action(state)
    if state.countdown is not None or phase == game.ACTION_FLIP_SECOND:
        return
    own, other = game.get_table(state).argmax(-1)
    top = game.get_top(state)
    clears = pairs(own).get(top, ())
    if clears and top > game.CARD_0 and phase != game.ACTION_REPLACE:
        kind = "offer" if phase == game.ACTION_DRAW_OR_TAKE else "drawn"
        yield kind, top - 2, [game.MASK_REPLACE + slot for slot in clears]
    if phase == game.ACTION_DRAW_OR_TAKE:
        return
    threats = pairs(other)
    if not threats:
        return
    safe = False
    gifts = defaultdict(list)
    for slot, card in enumerate(own.flat):
        if card >= game.CARD_SIZE or card == top or slot in clears:
            continue
        if card not in threats:
            safe = True
        elif card > game.CARD_0:
            gifts[int(card) - 2].append(game.MASK_REPLACE + slot)
    if safe:
        for rank, moves in gifts.items():
            yield "giveaway", rank, moves


@dataclass(frozen=True)
class Swap:
    pair_slot: int
    donor: int


def sweep_ranks(family):
    return (2, 10) if family == "late_giveaway" else RANKS


def sweep_swap(state, family, rank, moves):
    """Find a single pair-breaking swap valid throughout the rank sweep."""
    if len(moves) != 1:
        return None
    own, other = game.get_table(state).argmax(-1)
    gift = family.endswith("giveaway")
    late = family == "late_giveaway"
    ranks = sweep_ranks(family)
    varying = {r + 2 for r in ranks}
    card = rank + 2
    board = other if gift else own
    targets = pairs(board)
    if len(targets[card]) != 1 or varying.intersection(targets) - {card}:
        return None
    # The other slot must never complete a triplet as the rank changes.
    third = targets[card][0]
    col = third % 4
    third_card = board.flat[third]
    if third_card in varying:
        return None
    if gift:
        top = game.get_top(state)
        slot = moves[0] - game.MASK_REPLACE
        if top > game.CARD_0 or top in pairs(own):
            return None
        # Keep a non-gifting visible alternative at every rank and isolate
        # the same unique exchange in the primary two-versus-ten comparison.
        rest = np.delete(own.ravel(), slot)
        if np.isin(rest, [game.CARD_P2, game.CARD_P10]).any():
            return None
        if late:
            # A two competes mainly with closing or breaking another pair.
            if (
                game.get_facedown_count(state) != 1
                or np.count_nonzero(own[:, slot % 4] == card) != 1
            ):
                return None
            if any(
                i != slot
                and game.CARD_P1 < c < game.CARD_SIZE
                and np.count_nonzero(own[:, i % 4] == c) == 1
                for i, c in enumerate(own.flat)
            ):
                return None
        elif not any(c <= game.CARD_0 and c != top and c not in targets for c in rest):
            return None
        if any(
            i != slot and c in varying
            for i, c in enumerate(own.flat)
            if i % 4 == slot % 4
        ):
            return None
    if any(state.deck[r + 2] < 3 for r in ranks if r != rank):
        return None
    # Swapping two visible cards maintains counts and points. Do not create
    # or destroy any pair other than the intended one, including zero pairs.
    for donor, value in enumerate(board.flat):
        j = donor % 4
        if j == col or value >= game.CARD_SIZE or value == third_card:
            continue
        if np.count_nonzero(board[:, j] == value) != 1:
            continue
        if varying.intersection(board[:, j]):
            continue
        return Swap(next(i for i in range(col, 12, 4) if i != third), donor)
    return None


def sweep(state, family, rank, moves, swap):
    """Exchange three public cards with the unseen pool, then split the pair."""
    gift = family.endswith("giveaway")
    owner = int(gift)
    board = game.get_table(state).argmax(-1)
    original = rank + 2
    col = swap.pair_slot % 4
    rows = np.flatnonzero(board[owner, :, col] == original)
    for face in sweep_ranks(family):
        card = face + 2
        intact = replace(
            state,
            game=state.game.copy(),
            table=state.table.copy(),
            deck=state.deck.copy(),
        )
        intact.deck[original] += 3
        intact.deck[card] -= 3
        intact.table[owner, rows, col, original] = 0
        intact.table[owner, rows, col, card] = 1
        if gift:
            row, column = divmod(moves[0] - game.MASK_REPLACE, 4)
            intact.table[0, row, column, original] = 0
            intact.table[0, row, column, card] = 1
        else:
            intact.game[game.GAME_TOP + original] = 0
            intact.game[game.GAME_TOP + card] = 1
        split = replace(intact, table=intact.table.copy())
        slots = split.table[owner].reshape(12, -1)
        a, b = swap.pair_slot, swap.donor
        slots[[a, b]] = slots[[b, a]]
        yield face, intact, split
