"""Rebuild the frozen evaluation panel from the verified faceoff histories."""

import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import typer

from experiments.endgame_validation.oracle import MAX_HIDDEN
from skyjo.engine import game

from . import endings, panel, tactics
from .source import source

SEED = 20261222
PER_CELL = 256


@dataclass(frozen=True)
class Anchor:
    block: int
    game_index: int
    deal_seed: int
    round_index: int
    entry_index: int
    state: game.Skyjo

    def record(self, **extra):
        state = self.state
        return {
            "anchor": f"{self.block}/{self.game_index}/{self.round_index}/{self.entry_index}",
            "deal_seed": self.deal_seed,
            "seat": game.get_player(state),
            "legal": np.flatnonzero(game.actions(state)).tolist(),
            "state": panel.encode(state),
            **extra,
        }


def eligible(history):
    state = history[-2].state
    h = int(game.get_table(state)[..., game.FINGER_HIDDEN].sum())
    return h <= MAX_HIDDEN and h < state.deck.sum()


def exact_rows(block, played, rng):
    rounds = played.result.rounds
    for family, indices in (
        ("game", [len(rounds) - 1]),
        ("round", range(len(rounds) - 1)),
    ):
        candidates = [j for j in indices if eligible(rounds[j].history)]
        if not candidates:
            continue
        j = rng.choice(candidates)
        current = rounds[j]
        history = current.history
        for i in (len(history) - 2, len(history) - 3):
            entry = history[i]
            anchor = Anchor(
                block, played.global_game_index, played.play_seed, j, i, entry.state
            )
            labels = endings.labels(entry.state, family)
            if labels is None:
                # A continuing placement also rules out its predecessor.
                break
            row = anchor.record(**labels)
            if i == len(history) - 2:
                scores = (
                    current.cumulative_scores
                    if family == "game"
                    else current.round_scores
                )
                ours, theirs = np.roll(scores, -row["seat"])
                outcome = 0 if ours < theirs else 1 if ours == theirs else 2
                counts = labels["labels"][family]["totals"][
                    row["legal"].index(entry.action)
                ]
                if counts[outcome] == 0:
                    raise ValueError(
                        f"Impossible recorded settlement at {row['anchor']}"
                    )
            yield dict(row, id=f"{family}/{row['anchor']}")


def sample_deal(block, played, rng):
    candidates = defaultdict(list)
    for j, current in enumerate(played.result.rounds):
        for i, entry in enumerate(current.history):
            state = entry.state
            for family, rank, moves in tactics.opportunities(state):
                anchor = Anchor(
                    block, played.global_game_index, played.play_seed, j, i, state
                )
                candidates[family].append((anchor, rank, moves))

    # At most one candidate per deal per cell. Release the large history tensors
    # behind NumPy views before retaining a candidate across games.
    for family, items in candidates.items():
        rng.shuffle(items)
        seen = set()
        for anchor, rank, moves in items:
            state = anchor.state
            for cell in (rank, 0, "late") if family == "giveaway" else (rank, 0):
                if cell in seen:
                    continue
                swap = None
                kind = "late_giveaway" if cell == "late" else family
                if cell in (0, "late"):
                    swap = tactics.sweep_swap(state, kind, rank, moves)
                    if swap is None:
                        continue
                seen.add(cell)
                owned = replace(
                    state,
                    table=state.table.copy(),
                    game=state.game.copy(),
                    deck=state.deck.copy(),
                )
                yield (kind, cell), (replace(anchor, state=owned), rank, moves, swap)


def tactical_rows(family, anchor, rank, moves, swap):
    state = anchor.state
    event = "giveaway" if family == "late_giveaway" else family
    gift = event == "giveaway"
    phase = {
        game.ACTION_DRAW_OR_TAKE: "draw_or_take",
        game.ACTION_FLIP_OR_REPLACE: "place_after_draw",
        game.ACTION_REPLACE: "place_after_take",
    }[game.get_action(state)]
    board = game.get_table(state).argmax(-1)[int(gift)]
    third = tactics.pairs(board)[rank + 2]
    third_hidden = any(board.flat[k] == game.FINGER_HIDDEN for k in third)

    def record(s, face, condition, actions):
        row = replace(anchor, state=s).record(
            family=family,
            phase=phase,
            rank=face,
            condition=condition,
            anchor_rank=rank,
            moves=actions,
            third_hidden=third_hidden,
        )
        return dict(row, id=f"{family}/{row['anchor']}/{face}/{condition}")

    if swap is None:
        yield record(state, rank, "natural", moves)
        return
    for face, intact, split in tactics.sweep(state, family, rank, moves, swap):
        events = {(k, r): a for k, r, a in tactics.opportunities(intact)}
        actions = events[event, face]
        if not set(moves).issubset(actions) or any(
            (k, r) == (event, face) for k, r, _ in tactics.opportunities(split)
        ):
            raise ValueError("Invalid matched control")
        yield record(intact, face, "intact", actions)
        yield record(split, face, "split", actions)


def collect(games, counts):
    rng = random.Random(SEED)
    selected = defaultdict(list)
    for block, played in games:
        counts["games"] += 1
        counts["rounds"] += len(played.result.rounds)
        yield from exact_rows(block, played, rng)
        for key, item in sample_deal(block, played, rng):
            count_key = f"{key[0]}_{key[1] or 'sweep'}_eligible_deals"
            counts[count_key] += 1
            n = counts[count_key]
            bucket = selected[key]
            if n <= PER_CELL or key[0] == "late_giveaway":
                bucket.append(item)
            else:
                index = rng.randrange(n)
                if index < PER_CELL:
                    bucket[index] = item
        if counts["games"] % 256 == 0:
            print(f"Read {counts['games']} deals", flush=True)
    for family in ("offer", "drawn", "giveaway"):
        for cell in (0, *tactics.RANKS):
            bucket = selected[family, cell]
            if len(bucket) != PER_CELL:
                raise ValueError(
                    f"Incomplete {family} rank {cell} sample: {len(bucket)}"
                )
            for item in bucket:
                yield from tactical_rows(family, *item)
    for item in selected["late_giveaway", "late"]:
        yield from tactical_rows("late_giveaway", *item)


def build(output: Path):
    """Write a self-contained, deterministic held-out panel to a new directory."""
    if output.exists():
        raise FileExistsError(output)
    metadata, games = source()
    counts, sizes, ids = Counter(), Counter(), set()
    digest = hashlib.sha256()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "panel"
        stage.mkdir()
        with gzip.GzipFile(stage / "positions.jsonl.gz", mode="wb", mtime=0) as stream:
            for row in collect(games, counts):
                if row["id"] in ids:
                    raise ValueError("Duplicate scenario ID")
                ids.add(row["id"])
                sizes[row["family"] + "/" + row.get("condition", row["phase"])] += 1
                line = (
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode()
                stream.write(line)
                digest.update(line)
        manifest = {
            "format": panel.VERSION,
            "role": "evaluation only, reserve both seat orders",
            **metadata,
            "seed": SEED,
            "per_cell": PER_CELL,
            "max_hidden": MAX_HIDDEN,
            "collection": counts,
            "sizes": sizes,
            "positions": len(ids),
            "sha256": digest.hexdigest(),
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(sizes, digest.hexdigest())
    return manifest


if __name__ == "__main__":
    typer.run(build)
