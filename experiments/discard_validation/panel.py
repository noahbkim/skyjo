"""Status: manual
Purpose: Build the synthetic, matched discard-count validation set.
"""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import typer

from experiments.endgame_validation.oracle import draw_take_counts, placement_counts
from skyjo.analytics.behavior_controls import public_position
from skyjo.engine import game
from skyjo.simulation.recording import state_to_dict


def _levels(copies, grid):
    if grid:
        return ((copies - buried, buried) for buried in range(copies + 1))
    return zip(
        ("plentiful", "half", "one-left", "exhausted"),
        (0, copies // 2, copies - 1, copies),
        strict=True,
    )


def _row(state, family, block, level, faces, action, **details):
    legal = np.flatnonzero(game.actions(state)).tolist()
    indices = [f + 2 for f in faces]
    record = {
        "id": f"{block}/{level}",
        "family": family,
        "block": block,
        "level": level,
        "target_faces": list(faces),
        "target_action": action,
        "target_buried": int(state.game[game.GAME_DISCARDS + np.array(indices)].sum()),
        "target_remaining": int(state.deck[indices].sum()),
        "unseen": int(state.deck.sum()),
        "legal_actions": legal,
        "state": state_to_dict(state),
        **details,
    }
    if state.countdown is not None:
        counts = (
            draw_take_counts(state) if state.countdown == 2 else placement_counts(state)
        )
        if counts is None or counts[:, 3].any():
            raise ValueError(f"{block}: a legal line can continue the match")
        record["outcome_counts"] = counts[:, :3].tolist()
    return record


def _clears(grid):
    opponent = ((-1, None, None), (1, None, 0), (3, None, 4), (2, None, 5))
    for target, other in ((6, 9), (9, 6), (8, 11), (11, 8)):
        for donor in (7,) if grid else (7, 10):
            for layout in ("open", "late"):
                if layout == "open":
                    actor = (
                        (target, target, None),
                        (other, None, other),
                        (2, None, 0),
                        (3, 1, None),
                    )
                    target_slot, other_slot = 8, 5
                else:
                    actor = (
                        (2, 0, 1),
                        (other, other, None),
                        (3, 1, 4),
                        (None, target, target),
                    )
                    target_slot, other_slot = 3, 9
                block = f"clear-{layout}-{target}-vs-{other}-donor{donor}"
                for other_left in range(9) if grid else (4,):
                    sweep = f"{block}-other{other_left}" if grid else block
                    for level, buried in _levels(8, grid):
                        discards = {
                            target: buried,
                            donor: 8 - buried,
                            other: 8 - other_left,
                        }
                        if grid:
                            discards[10] = other_left
                        state = public_position(
                            actor,
                            opponent,
                            top=12,
                            phase=game.ACTION_FLIP_OR_REPLACE,
                            discards=discards,
                        )
                        yield _row(
                            state,
                            "clear_choice",
                            sweep,
                            level,
                            (target,),
                            game.MASK_FLIP + target_slot,
                            other_face=other,
                            other_action=game.MASK_FLIP + other_slot,
                        )

            # On the final flip only a matching card wins. Other placements lose
            # even if the hidden slot completes the column during settlement.
            block = f"must-clear-{target}-donor{donor}"
            actor = ((target, target, None), (0, 1, -1), (1, -1, 0), (-1, 0, 1))
            closer = ((0, 0, 1),) * 4
            base = public_position(
                actor, closer, top=12, phase=game.ACTION_FLIP_OR_REPLACE, discards={}
            )
            available = {f: int(base.deck[f + 2]) for f in range(-2, 13)}
            neutral = _copies(
                available, [f for f in available if f not in (target, donor)]
            )
            for pool in (16, 40, 80, 118) if grid else (118,):
                fixed = Counter(neutral[: 118 - pool])
                sweep = f"{block}-pool{pool}" if grid else block
                for level, buried in _levels(8, grid):
                    discards = dict(fixed) | {target: buried, donor: 8 - buried}
                    state = public_position(
                        actor,
                        closer,
                        top=12,
                        phase=game.ACTION_FLIP_OR_REPLACE,
                        discards=discards,
                        scores=(99, 96),
                        final=True,
                        turn=121 if grid else None,
                    )
                    yield _row(
                        state, "must_clear", sweep, level, (target,), game.MASK_FLIP + 8
                    )


def _copies(counts, faces):
    """Interleave ranks to spread depletion across all available target ranks."""
    return [
        f for copy in range(max(counts.values())) for f in faces if counts[f] > copy
    ]


def _endgames(grid):
    opponent = ((0, 1, 2),) * 4  # The closer finishes with at least 102 points.
    boards = (
        ((2, 3, None), (0, 1, 3), (1, 3, 2), (0, 2, 3)),
        ((2, 0, 3), (1, None, 3), (1, 0, 2), (3, 2, 1)),
    )
    for layout, actor in enumerate(boards):
        for cutoff in (4, 5):
            for offer, top in (("tie", cutoff), ("gamble", 12)):
                yield from _score_sweep(
                    actor, opponent, layout, cutoff, offer, top, grid
                )


def _score_sweep(actor, opponent, layout, cutoff, offer, top, grid):
    faces = tuple(range(-2, cutoff))
    row, col = next(
        (r, c)
        for c, cards in enumerate(actor)
        for r, face in enumerate(cards)
        if face is None
    )
    # With both neighbors of the hidden card exhausted, even a blind draw
    # followed by a visible replacement cannot create a triple.
    neighbors = set(actor[col]) - {None}
    points = sum(f for cards in actor for f in cards if f is not None)
    base = public_position(
        actor,
        opponent,
        top=top,
        discards={},
        phase=game.ACTION_DRAW_OR_TAKE,
    )
    available = {f: int(base.deck[f + 2]) for f in range(-2, 13)}
    fixed = {f: available[f] for f in neighbors}
    winners = _copies(available, [f for f in faces if f not in neighbors])
    losers = _copies(available, range(cutoff + 1, 13))
    # Start with more wins than losses. Exchange one buried losing
    # card for each newly buried winner, keeping the pool size fixed.
    live_losses = len(winners) // 2
    baseline_ties = available[cutoff] if offer == "tie" else 0
    tie_levels = (
        (0, available[cutoff] // 2, available[cutoff]) if grid else (baseline_ties,)
    )
    for tie_left in tie_levels:
        starting_losses = live_losses + baseline_ties - tie_left
        if not 0 <= starting_losses <= len(losers) - len(winners):
            raise ValueError("Insufficient losing cards for the matched sweep")
        for level, buried in _levels(len(winners), grid):
            discards = Counter(fixed)
            discards[cutoff] = available[cutoff] - tie_left
            discards.update(winners[:buried])
            discards.update(losers[starting_losses + buried :])
            for phase, family, action in (
                (
                    game.ACTION_FLIP_OR_REPLACE,
                    "score_flip",
                    game.MASK_FLIP + row * game.COLUMN_COUNT + col,
                ),
                (game.ACTION_DRAW_OR_TAKE, "score_draw", game.MASK_DRAW),
            ):
                state = public_position(
                    actor,
                    opponent,
                    top=top,
                    phase=phase,
                    discards=discards,
                    scores=(102 - points - cutoff, 90),
                    final=True,
                    turn=discards.total() + 9,
                )
                block = f"{family}-board{layout}-below{cutoff}-{offer}"
                if grid:
                    block += f"-ties{tie_left}"
                yield _row(
                    state,
                    family,
                    block,
                    level,
                    faces,
                    action,
                    offer=offer,
                    tie_face=cutoff,
                )


def build(output: Path, *, grid: bool = False):
    """Write reproducible, gzip-compressed public positions and exact labels."""
    rows = sorted((*_clears(grid), *_endgames(grid)), key=lambda r: r["id"])
    if grid:
        maxima = {}
        for row in rows:
            block = row["block"]
            maxima[block] = max(maxima.get(block, 0), row["target_remaining"])
        for row in rows:
            row["initial_target_remaining"] = maxima[row["block"]]
            row["additional_buried"] = maxima[row["block"]] - row["target_remaining"]
            for face, count in (
                ("other_face", "other_remaining"),
                ("tie_face", "tie_remaining"),
            ):
                if face in row:
                    row[count] = row["state"]["deck"][row[face] + 2]
    data = b"".join(
        (json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode()
        for r in rows
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    packed = gzip.compress(data, mtime=0)
    with output.open("xb") as stream:
        stream.write(packed)
    digest = hashlib.sha256(data).hexdigest()
    print(f"{len(rows)} positions, SHA-256 {digest}")
    return digest


if __name__ == "__main__":
    typer.run(build)
