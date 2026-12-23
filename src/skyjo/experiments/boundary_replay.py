"""Game-delimited, value-only boundary examples from frozen replay snapshots."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skyjo.engine import game as sj
from skyjo.experiments import replay_pool, selfplay_bank
from skyjo.learning import boundary_data


@dataclass(frozen=True)
class BoundaryReplay:
    rows: np.ndarray  # [cumulative seat 0, cumulative seat 1, next starter, credit 0]
    deal_seeds: np.ndarray
    game_offsets: np.ndarray
    sources: list[dict]
    fingerprint: str


def _history_rows(stream, manifest, game_index):
    offset, end = manifest["history_offsets"][game_index : game_index + 2]
    stream.seek(offset)
    with np.load(io.BytesIO(stream.read(end - offset)), allow_pickle=False) as history:
        # Shards compress each game separately. Only score/turn metadata enters
        # validation; the examples themselves contain no board information.
        scores = history["cumulative"]
        starters = history["ending"]
        turns = history["turn"]
        lengths = history["round_lengths"]
        charged = history["scores"]
        ends = lengths.cumsum() - 1
        if not len(ends) or not len(turns):
            raise ValueError("Archive has no completed rounds")
        opening = history["game"][0, sj.GAME_SCORES : sj.GAME_SCORES + 2]
        initial = np.roll(opening, turns[0] % 2)
        if (
            np.any(lengths < 1)
            or ends[-1] + 1 != len(turns)
            or not np.array_equal(turns[ends] % 2, starters)
            or not np.array_equal(turns[ends[:-1] + 1] % 2, starters[:-1])
            or charged.shape != scores.shape
            or not np.array_equal(initial + charged.cumsum(axis=0), scores)
        ):
            raise ValueError("Archive round scores or physical starters disagree")
        return boundary_data.settled_boundary_rows(scores, starters)


def _leaf_games(leaf, ranges):
    for part in leaf.metadata["shards"]:
        selections = []
        for span in ranges:
            first = max(part["first"], span["start"] - part["start"])
            last = min(part["last"], span["stop"] - part["start"])
            if first < last:
                selections.append(range(first, last))
        if not selections:
            continue
        manifest = leaf._checked_manifest(part)
        path = selfplay_bank._shard_dir(leaf.bank, part["start"]) / "history.bin"
        selfplay_bank._verify_file(path, manifest["sha256"]["history.bin"])
        with path.open("rb") as stream:
            for selected in selections:
                for i in selected:
                    yield _history_rows(stream, manifest, i), manifest["play_seeds"][i]


def extract_boundaries(path: Path) -> BoundaryReplay:
    """Honor source game ranges, paired trajectories, and registered deal exclusions."""
    path = Path(path).resolve()
    replay = replay_pool.open_replay(path)
    if replay.players != 2:
        raise ValueError("Pre-deal value training requires two-player replay")
    if isinstance(replay, replay_pool.PoolReplay):
        sources = [
            (replay._leaves[i], ref["ranges"], ref["path"])
            for i, ref in enumerate(replay.metadata["sources"])
            if ref["games"]
        ]
    else:
        sources = [(replay, [replay.metadata], path.name)]
    rows, seeds, summaries, offsets = [], [], [], [0]
    for leaf, ranges, name in sources:
        start = len(seeds)
        for game, seed in _leaf_games(leaf, ranges):
            rows.append(game)
            seeds.append(seed)
            offsets.append(offsets[-1] + len(game))
        summaries.append(
            {
                "path": name,
                "fingerprint": leaf.metadata["fingerprint"],
                "games": len(seeds) - start,
                "distinct_deals": len(set(seeds[start:])),
                "boundaries": offsets[-1] - offsets[start],
            }
        )
    if len(seeds) != replay.metadata["games"]:
        raise ValueError("Extracted game count differs from frozen replay selection")
    return BoundaryReplay(
        np.concatenate(rows),
        np.asarray(seeds, dtype=np.uint64),
        np.asarray(offsets, dtype=np.int64),
        summaries,
        replay.metadata["fingerprint"],
    )
