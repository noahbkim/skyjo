"""Matched, two-player public positions for behavioral validation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from skyjo.engine import game

from .behavior_cases import ProbeCase

_BURIED = (0, 2, 5, 8)
_OPPONENT = ((-1, None, None), (1, None, 0), (3, None, 4), (2, None, 5))


def public_position(
    actor, opponent, *, top, phase, discards, scores=(0, 0), final=False, turn=None
):
    """Construct from public face values; unknown board cards stay in the unseen pool."""
    state = game.new(players=2, top=top + 2)
    for player, columns in enumerate((actor, opponent)):
        for column, cards in enumerate(columns):
            for row, value in enumerate(cards):
                if value is not None:
                    card = value + 2
                    state.table[player, row, column, game.FINGER_HIDDEN] = 0
                    state.table[player, row, column, card] = 1
                    state.deck[card] -= 1
    for face, count in discards.items():
        index = face + 2
        state.game[game.GAME_DISCARDS + index] = count
        state.deck[index] -= count
    state.game[game.GAME_ACTION : game.GAME_ACTION + game.ACTION_SIZE] = 0
    state.game[game.GAME_ACTION + phase] = 1
    state.game[game.GAME_SCORES : game.GAME_SCORES + 2] = scores
    # Previous own/opponent turns are two/one turns before this decision.
    if turn is None:
        turn = 39 if final else 22
    state.game[game.GAME_LAST_REVEALED_TURNS : game.GAME_LAST_REVEALED_TURNS + 2] = (
        turn - 2,
        turn - 1,
    )
    final_actions = 2 if phase == game.ACTION_DRAW_OR_TAKE else 1
    state = replace(state, turn=turn, countdown=final_actions if final else None)
    if np.any(state.deck < 0) or any(count < 0 for count in discards.values()):
        raise ValueError("Control uses more copies of a rank than the deck contains")
    game.validate(state)
    return state


def _build_cases():
    for rank in (8, 10):
        for layout, other_target_card in (("two-hidden", None), ("one-hidden", 3)):
            actor = (
                (rank, other_target_card, None),
                (0, 4, None),
                (7, None, 1),
                (-1, 5, None),
            )
            for donor in (rank - 1, rank + 1):
                block = f"build-{rank}-{layout}-donor{donor}"
                for buried in _BURIED:
                    state = public_position(
                        actor,
                        _OPPONENT,
                        top=rank,
                        phase=game.ACTION_DRAW_OR_TAKE,
                        discards={rank: buried, donor: 8 - buried},
                    )
                    yield ProbeCase(
                        id=f"{block}-buried{buried}",
                        family="build",
                        block=block,
                        state=state,
                        tags={
                            "rank": rank,
                            "target_column": 0,
                            "layout": layout,
                            "donor": donor,
                            "buried": buried,
                            "remaining": int(state.deck[rank + 2]),
                            "unseen": int(state.deck.sum()),
                        },
                        events={"take": (game.MASK_TAKE,)},
                        search=rank == 10 and layout == "two-hidden" and donor == 9,
                    )


def _abandon_cases():
    for rank in (8, 10):
        for third in ("hidden", "visible"):
            for own_hidden in (2, 6):
                actor = [
                    [rank, rank, None if third == "hidden" else 5],
                    [7, 0, -1],
                    [3, 1, -1],
                    [5, 0, 4],
                ]
                # Spread hidden alternatives across the other columns. The available
                # pair and total hidden count vary independently in this design.
                hidden_elsewhere = own_hidden - (third == "hidden")
                slots = [(r, c) for r in (2, 1) for c in (1, 2, 3)]
                for row, column in slots[:hidden_elsewhere]:
                    actor[column][row] = None
                block = f"abandon-{rank}-{third}-hidden{own_hidden}"
                for incoming in (2, 11):
                    state = public_position(
                        actor,
                        _OPPONENT,
                        top=incoming,
                        phase=game.ACTION_FLIP_OR_REPLACE,
                        discards={rank: 2, 6: 6},
                    )
                    actions = tuple(map(int, game.get_actions(state)))
                    break_pair = (
                        game.MASK_REPLACE,
                        game.MASK_REPLACE + game.COLUMN_COUNT,
                    )
                    yield ProbeCase(
                        id=f"{block}-draw{incoming}",
                        family="abandon",
                        block=block,
                        state=state,
                        tags={
                            "rank": rank,
                            "target_column": 0,
                            "buried": 2,
                            "third": third,
                            "incoming": incoming,
                            "own_hidden": own_hidden,
                        },
                        events={
                            "break_pair": break_pair,
                            "flip": tuple(a for a in actions if a < game.MASK_REPLACE),
                            "elsewhere": tuple(
                                a
                                for a in actions
                                if a >= game.MASK_REPLACE and a not in break_pair
                            ),
                        },
                        search=rank == 10 and own_hidden == 2,
                    )


def _score_cases(base):
    for case in base:
        tags = case.tags
        if case.family == "build":
            selected = tags["rank"] == 10 and tags["buried"] == 2 and tags["donor"] == 9
        else:
            selected = (
                tags["rank"] == 10 and tags["own_hidden"] == 2 and tags["incoming"] == 2
            )
        if not selected:
            continue
        block = f"score-{case.id}"
        for maximum in (30, 90):
            for standing, scores in (
                ("ahead", (maximum - 20, maximum)),
                ("tied", (maximum, maximum)),
                ("behind", (maximum, maximum - 20)),
            ):
                state = replace(case.state, game=case.state.game.copy())
                state.game[game.GAME_SCORES : game.GAME_SCORES + 2] = scores
                yield replace(
                    case,
                    id=f"{block}-max{maximum}-{standing}",
                    family=f"score_{case.family}",
                    block=block,
                    state=state,
                    tags={**tags, "maximum": maximum, "standing": standing},
                    search=case.search
                    and (case.family == "build" or tags["third"] == "hidden"),
                )


def _exact_cases():
    # The opponent finishes on at least 100. A matching reveal clears 30 points;
    # even the best nonmatching reveal or replacement loses the game.
    actor = ((10, 10, None), (0, 1, -1), (0, 1, -1), (0, 1, -1))
    opponent = ((0, 0, 1),) * 4
    for buried in _BURIED:
        state = public_position(
            actor,
            opponent,
            top=12,
            phase=game.ACTION_FLIP_OR_REPLACE,
            discards={10: buried, 9: 8 - buried},
            scores=(99, 96),
            final=True,
        )
        yield ProbeCase(
            id=f"exact-ten-buried{buried}",
            family="exact",
            block="exact-ten",
            state=state,
            tags={
                "rank": 10,
                "target_column": 0,
                "buried": buried,
                "remaining": 8 - buried,
                "unseen": 118,
                "exact_win": (8 - buried) / 118,
            },
            events={"flip_to_win": (game.MASK_FLIP + 2 * game.COLUMN_COUNT,)},
            search=True,
        )


def control_cases() -> list[ProbeCase]:
    """Return a stable bank of depletion, commitment, score, and exact terminal probes."""
    base = [*_build_cases(), *_abandon_cases()]
    return [*base, *_score_cases(base), *_exact_cases()]
