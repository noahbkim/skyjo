"""Immutable, position-uniform training pools over named self-play and match snapshots."""

from __future__ import annotations

import os
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from skyjo.experiments import selfplay_bank as bank
from skyjo.learning.batches import CORE_TARGET_NAMES

POOL_FORMAT = "skyjo-replay-pool"
LEAF_FORMAT = "skyjo-selfplay-snapshot"


def reserved_deals():
    """Whole two-player deals reserved for validation across all replay sources."""
    panels = bank._read(Path(__file__).with_name("holdouts.json"))
    return frozenset(seed for seeds in panels.values() for seed in seeds)


def _leaf(path, *, map_cache=None):
    if bank._read(path).get("format") != LEAF_FORMAT:
        raise ValueError(f"Expected a named bank snapshot at {path}")
    return bank.SnapshotReplay(path, map_cache=map_cache)


def _reference(path, output, replay):
    return {
        "path": os.path.relpath(path, output.parent),
        "fingerprint": replay.metadata["fingerprint"],
        "bank_id": replay.metadata["bank_id"],
    }


def _digest(manifest):
    # Like a leaf snapshot's bank_path, relative locators can change when
    # materializing the same selection in another experiment directory.
    content = dict(manifest)
    for key in ("sources", "exclude"):
        content[key] = [
            {k: v for k, v in ref.items() if k != "path"} for ref in manifest[key]
        ]
    return bank._fingerprint(content)


def _parts(replay):
    for part in replay.metadata["shards"]:
        yield part, replay._checked_manifest(part)


def _target_recipe(manifest):
    # Loss weights do not affect stored labels. Observed outcomes do not use
    # the resampling budget, even when a generating config supplies it.
    if set(manifest["target_names"]) == set(CORE_TARGET_NAMES):
        return {}
    recipe = manifest["recipe"]["auxiliary_targets"]
    mode = recipe.get("mode", "observed")
    return (
        {"mode": mode, "samples": recipe.get("samples", 32)}
        if mode == "resampled"
        else {"mode": mode}
    )


def _select_games(replay, holdout_seeds):
    ranges, models = [], Counter()
    cursor = 0
    recipe = None
    for part, manifest in _parts(replay):
        current_recipe = _target_recipe(manifest)
        if recipe is not None and recipe != current_recipe:
            raise ValueError("Incompatible target recipes within a source snapshot")
        recipe = current_recipe
        for i in range(part["first"], part["last"]):
            game = manifest["start"] + i
            end = cursor + manifest["lengths"][i]
            if manifest["play_seeds"][i] not in holdout_seeds:
                if ranges and ranges[-1]["stop"] == game:
                    ranges[-1].update(stop=game + 1, row_stop=end)
                else:
                    ranges.append(
                        {
                            "start": game,
                            "stop": game + 1,
                            "row_start": cursor,
                            "row_stop": end,
                        }
                    )
                models[manifest["checkpoint_sha256"]] += 1
            cursor = end
    if cursor != len(replay):
        raise ValueError("Source shard lengths differ from snapshot position count")
    return ranges, models, recipe


def make_pool(sources, output, *, exclude=()) -> dict:
    """Freeze source order and whole games, excluding deals seen in any holdout.

    Every input is a named leaf snapshot. Overlapping ranges of one source bank
    are an error. Different games on the same deal remain distinct training games.
    """
    output = Path(output).resolve()
    held_out, holdout_seeds = [], set()
    for path in map(Path, exclude):
        leaf = _leaf(path)
        held_out.append(_reference(path.resolve(), output, leaf))
        for part, manifest in _parts(leaf):
            holdout_seeds.update(manifest["play_seeds"][part["first"] : part["last"]])

    reserved = reserved_deals()
    selected, models, intervals = [], Counter(), defaultdict(list)
    players, names, recipe = None, None, None
    total_games, total_positions = 0, 0
    for path in map(Path, sources):
        leaf = _leaf(path)
        info = leaf.metadata
        previous = intervals[info["bank_id"]]
        if any(a < info["stop"] and info["start"] < b for a, b in previous):
            raise ValueError(f"Overlapping game ranges from the same bank at {path}")
        previous.append((info["start"], info["stop"]))
        excluded = holdout_seeds | reserved if leaf.players == 2 else holdout_seeds
        ranges, counts, current_recipe = _select_games(leaf, excluded)
        if names is None:
            players, names, recipe = leaf.players, leaf.target_names, current_recipe
        if (
            leaf.players != players
            or set(leaf.target_names) != set(names)
            or current_recipe != recipe
        ):
            raise ValueError(
                f"Incompatible player count, target schema or recipe at {path}"
            )
        games = sum(counts.values())
        positions = sum(r["row_stop"] - r["row_start"] for r in ranges)
        selected.append(
            {
                **_reference(path.resolve(), output, leaf),
                "ranges": ranges,
                "games": games,
                "positions": positions,
                "excluded_games": info["games"] - games,
                "excluded_positions": len(leaf) - positions,
                "models": dict(counts),
            }
        )
        models.update(counts)
        total_games += games
        total_positions += positions
    if not total_games:
        raise ValueError("No training games remain after excluding held-out deals")
    identity = {
        "sources": [s["fingerprint"] for s in selected],
        "exclude": [s["fingerprint"] for s in held_out],
    }
    if players == 2:
        identity["reserved_deals_sha256"] = bank._fingerprint(sorted(reserved))
    manifest = {
        "format": POOL_FORMAT,
        "version": 1,
        "bank_id": "pool:" + bank._fingerprint(identity),
        "sources": selected,
        "exclude": held_out,
        "start": 0,
        "stop": total_games,
        "games": total_games,
        "positions": total_positions,
        "models": dict(models),
        "players": players,
        "target_names": list(names),
        "auxiliary_targets": recipe,
    }
    if players == 2:
        manifest["reserved_deals_sha256"] = identity["reserved_deals_sha256"]
    manifest["fingerprint"] = _digest(manifest)
    bank.immutable_json(output, manifest)
    return manifest


def _verified_source(directory, ref, *, map_cache=None):
    replay = _leaf(directory / ref["path"], map_cache=map_cache)
    if any(replay.metadata[key] != ref[key] for key in ("fingerprint", "bank_id")):
        raise ValueError(f"Replay pool source identity changed at {ref['path']}")
    return replay


class PoolReplay(bank.PositionReplay):
    """Resolve pooled row and game indices back to the original disk-backed data."""

    def __init__(self, path):
        path = Path(path)
        manifest = bank._read(path)
        fingerprint = manifest.pop("fingerprint")
        if (
            fingerprint != _digest(manifest)
            or manifest["format"] != POOL_FORMAT
            or manifest["version"] != 1
        ):
            raise ValueError("Invalid replay pool fingerprint or format")
        self.metadata = {**manifest, "fingerprint": fingerprint}
        self.players = manifest["players"]
        self.target_names = tuple(manifest["target_names"])
        map_cache = OrderedDict()
        self._leaves = {
            i: _verified_source(path.parent, s, map_cache=map_cache)
            for i, s in enumerate(manifest["sources"])
            if s["games"]
        }
        self._dtype = bank._row_dtype(self.players, self.target_names)
        sources, rows, games, row_offsets, game_offsets = [], [], [], [], []
        row = game = 0
        for i, source in enumerate(manifest["sources"]):
            for r in source["ranges"]:
                sources.append(i)
                row_offsets.append(r["row_start"] - row)
                game_offsets.append(r["start"] - game)
                row += r["row_stop"] - r["row_start"]
                game += r["stop"] - r["start"]
                rows.append(row)
                games.append(game)
        self._sources = np.asarray(sources)
        self._row_ends, self._game_ends = np.asarray(rows), np.asarray(games)
        self._row_offsets = np.asarray(row_offsets)
        self._game_offsets = np.asarray(game_offsets)

    def __len__(self):
        return self.metadata["positions"]

    def _packed_rows(self, indices):
        spans = np.searchsorted(self._row_ends, indices, side="right")
        sources = self._sources[spans]
        local = indices + self._row_offsets[spans]
        packed = np.empty(len(indices), dtype=self._dtype)
        for source in np.unique(sources):
            subset = sources == source
            selected = self._leaves[source]._packed_rows(local[subset])
            if selected.dtype != self._dtype:
                selected = selected[list(self._dtype.names)]
            packed[subset] = selected
        return packed

    def _locate_game(self, game):
        if (
            not isinstance(game, (int, np.integer))
            or not 0 <= game < self.metadata["games"]
        ):
            raise IndexError("Game is outside this pool")
        span = np.searchsorted(self._game_ends, game, side="right")
        return self._sources[span], int(game + self._game_offsets[span])

    def game_provenance(self, game):
        source, original = self._locate_game(game)
        ref = self.metadata["sources"][source]
        return {
            **self._leaves[source].game_provenance(original),
            "pool_game_id": int(game),
            "source_game_id": original,
            "source_snapshot": ref["path"],
            "source_fingerprint": ref["fingerprint"],
            "bank_id": ref["bank_id"],
        }

    def read_game(self, game):
        """Return the original game, including its bank-local ID used to derive labels."""
        source, original = self._locate_game(game)
        return self._leaves[source].read_game(original)


def open_replay(path: Path) -> bank.SnapshotReplay | PoolReplay:
    """Open a frozen leaf snapshot or a named training pool."""
    path = Path(path)
    fmt = bank._read(path).get("format")
    if fmt == POOL_FORMAT:
        return PoolReplay(path)
    if fmt == LEAF_FORMAT:
        return bank.SnapshotReplay(path)
    raise ValueError(f"Unknown replay manifest format at {path}")


def open_training_replay(path: Path) -> bank.SnapshotReplay | PoolReplay:
    """Check direct snapshots and older frozen pools without restricting inspection."""
    replay = open_replay(path)
    if replay.players != 2:
        return replay
    reserved = reserved_deals()
    if isinstance(replay, PoolReplay):
        sources = (
            (leaf, replay.metadata["sources"][i]["ranges"])
            for i, leaf in replay._leaves.items()
        )
    else:
        sources = [(replay, [replay.metadata])]
    for leaf, ranges in sources:
        for part, shard in _parts(leaf):
            for i in range(part["first"], part["last"]):
                seed = shard["play_seeds"][i]
                if seed in reserved and any(
                    r["start"] <= part["start"] + i < r["stop"] for r in ranges
                ):
                    raise ValueError(
                        f"Deal {seed} is held out for validation. Rebuild the training pool."
                    )
    return replay
