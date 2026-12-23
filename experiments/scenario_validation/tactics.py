"""Recognize public board patterns in the frozen tactical panel."""

from collections import defaultdict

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


def sweep_ranks(family):
    return (2, 10) if family == "late_giveaway" else RANKS
