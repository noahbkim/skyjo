"""Immutable self-play shards and game-disjoint, disk-backed views of their replay."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import tempfile
import uuid
from bisect import bisect_left
from collections import Counter, OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np

from skyjo.engine import game as sj
from skyjo.learning import batches, objectives, observations, targets
from skyjo.simulation.jobs import GeneratedGame, derive_game_seed
from skyjo.simulation.play import GameResult, RoundHistoryEntry, RoundResult

MAX_OPEN_SHARDS = 64


def _encoded(data):
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _fingerprint(data):
    return hashlib.sha256(_encoded(data)).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=2048)
def _file_digest(path, identity):
    # A previously verified immutable file can be shared by many snapshots.
    # Inode, size, and change time distinguish a replacement or a later edit.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_file(path, expected):
    stat = path.stat()
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
    if _file_digest(path, identity) != expected:
        raise ValueError(f"Shard checksum mismatch at {path}")


def sync_directory(path: Path) -> None:
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _publish_json(path, data):
    """Publish a fully written file without replacing another publisher's result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-") as stream:
        stream.write(_encoded(data) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, path)
            sync_directory(path.parent)
        except FileExistsError:
            return _read(path)
    return data


def immutable_json(path: Path, data: dict) -> None:
    if _encoded(_publish_json(Path(path), data)) != _encoded(data):
        raise ValueError(f"Conflicting immutable record {path}")


def initialize_bank(bank: Path, config: dict) -> dict:
    bank = Path(bank)
    (bank / "shards").mkdir(parents=True, exist_ok=True)
    header = {"format": "skyjo-selfplay-bank", "version": 1, "config": config}
    existing = _publish_json(
        bank / "bank.json", {**header, "bank_id": uuid.uuid4().hex}
    )
    if _encoded({k: existing.get(k) for k in header}) != _encoded(
        header
    ) or not existing.get("bank_id"):
        raise ValueError(f"Bank configuration or format differs at {bank}")
    return existing


def _pack_bits(values):
    return np.packbits(values.reshape(len(values), -1).astype(np.uint8), axis=1)


def _save_history(stream, game):
    """Each game is an independently compressed NumPy archive in the shard."""
    rounds = game.result.rounds
    entries = [e for r in rounds for e in r.history]
    states = [e.state for e in entries]
    arrays = {
        "round_lengths": [len(r.history) for r in rounds],
        "scores": [r.round_scores for r in rounds],
        "cumulative": [r.cumulative_scores for r in rounds],
        "ending": [r.ending_player for r in rounds],
        "game": np.stack([s.game for s in states]),
        "table": _pack_bits(np.stack([s.table for s in states])),
        "deck": np.stack([s.deck for s in states]),
        "turn": [s.turn for s in states],
        "pending": [
            s.pending_card if s.pending_card is not None else -1 for s in states
        ],
        "countdown": [s.countdown if s.countdown is not None else -1 for s in states],
        "action": [e.action if e.action is not None else -1 for e in entries],
        "trainable": [e.trainable for e in entries],
    }
    for name in ("action_probabilities", "training_policy"):
        policies = [getattr(e, name) for e in entries]
        present = [p is not None for p in policies]
        arrays[name + "_present"] = present
        if any(present):
            arrays[name] = np.stack([p for p in policies if p is not None])
    # A separate buffer keeps NumPy's zip offsets relative to the game's own archive.
    with io.BytesIO() as encoded:
        np.savez_compressed(encoded, **arrays)
        stream.write(encoded.getbuffer())


def _load_history(raw, game_id, play_seed, players):
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    table_shape = (sj.PLAYER_COUNT, sj.ROW_COUNT, sj.COLUMN_COUNT, sj.FINGER_SIZE)
    tables = np.unpackbits(data["table"], axis=1, count=int(np.prod(table_shape)))
    tables = tables.reshape(-1, *table_shape).astype(np.int16)
    policies = {}
    for name in ("action_probabilities", "training_policy"):
        values = iter(data.get(name, ()))
        policies[name] = [
            next(values) if flag else None for flag in data[name + "_present"]
        ]
    entries = []
    for i, turn in enumerate(data["turn"]):
        pending, countdown, action = (
            int(data[k][i]) for k in ("pending", "countdown", "action")
        )
        state = sj.Skyjo(
            data["game"][i],
            tables[i],
            data["deck"][i],
            players,
            int(turn),
            None if pending == -1 else pending,
            None if countdown == -1 else countdown,
        )
        entries.append(
            RoundHistoryEntry(
                state,
                None if action == -1 else action,
                policies["action_probabilities"][i],
                policies["training_policy"][i],
                bool(data["trainable"][i]),
            )
        )
    rounds = []
    offset = 0
    for i, size in enumerate(data["round_lengths"]):
        end = offset + int(size)
        rounds.append(
            RoundResult(
                entries[offset:end],
                tuple(map(int, data["scores"][i])),
                tuple(map(int, data["cumulative"][i])),
                int(data["ending"][i]),
            )
        )
        offset = end
    return GeneratedGame(game_id, play_seed, GameResult(tuple(rounds)))


def _row_dtype(players, target_names):
    spatial = int(np.prod(observations.spatial_input_shape(players)))
    fields = [
        ("spatial", "u1", ((spatial + 7) // 8,)),
        ("nonspatial", "<f4", observations.get_non_spatial_input_shape(players)),
        ("mask", "u1", ((sj.MASK_SIZE + 7) // 8,)),
    ]
    for name in target_names:
        fields.append((name, "<f4", (sj.MASK_SIZE if name == "policy" else players,)))
    return np.dtype(fields)


def _shard_dir(bank, start):
    return bank / "shards" / f"{start:012d}"


def _manifest(directory):
    result = _read(directory / "manifest.json")
    digest = result.pop("fingerprint")
    if _fingerprint(result) != digest or int(directory.name) != result["start"]:
        raise ValueError(f"Invalid shard manifest at {directory}")
    return {**result, "fingerprint": digest}


def write_shard(
    bank: Path,
    assignment: dict,
    games: list[GeneratedGame],
    *,
    run_seed,
    auxiliary_objectives,
    auxiliary_targets,
) -> None:
    """Commit the first complete result for this exact assignment."""
    bank = Path(bank)
    header = _read(bank / "bank.json")
    config = header["config"]
    start, count = assignment["start"], assignment["count"]
    if type(start) is not int or start < 0 or type(count) is not int or count < 1:
        raise ValueError("Assignment requires a nonnegative start and a positive count")
    if (
        not isinstance(assignment.get("checkpoint_sha256"), str)
        or not assignment["checkpoint_sha256"]
    ):
        raise ValueError("Missing generating checkpoint identity")
    games = sorted(games, key=lambda g: g.global_game_index)
    if len(games) != count or any(
        g.global_game_index != i or g.play_seed != derive_game_seed(run_seed, i)
        for i, g in enumerate(games, start)
    ):
        raise ValueError("Generated game IDs or seeds differ from the assignment")
    resolved = objectives.resolve(auxiliary_objectives)
    players = len(games[0].result.final_scores)
    if players != header["config"].get("players", players) or any(
        len(g.result.final_scores) != players for g in games
    ):
        raise ValueError("Player count differs between bank and generated games")
    recipe = {
        "run_seed": int(run_seed),
        "auxiliary_objectives": resolved.weights,
        "auxiliary_targets": auxiliary_targets or {},
    }
    if (
        config.get("seed", run_seed) != run_seed
        or objectives.resolve(config.get("auxiliary_objectives", resolved)).weights
        != resolved.weights
        or config.get("auxiliary_targets", auxiliary_targets or {})
        != (auxiliary_targets or {})
    ):
        raise ValueError("Seed or auxiliary target recipe differs from the bank")
    target_names = [*batches.CORE_TARGET_NAMES, *resolved.weights]
    destination = _shard_dir(bank, start)

    def already_committed():
        existing = _manifest(destination)
        if (
            existing["bank_id"] != header["bank_id"]
            or _encoded(existing["assignment"]) != _encoded(assignment)
            or _encoded(existing["recipe"]) != _encoded(recipe)
        ):
            raise ValueError(f"Conflicting assignment or target recipe at game {start}")

    if destination.exists():
        already_committed()
        return
    with tempfile.TemporaryDirectory(
        prefix=".pending-", dir=destination.parent
    ) as staging:
        directory = Path(staging) / "shard"
        directory.mkdir()
        lengths, target_seeds, history_offsets, hashes = _write_payload(
            directory,
            games,
            resolved,
            auxiliary_targets or {},
            run_seed,
            players,
            target_names,
        )
        record = {
            "bank_id": header["bank_id"],
            "start": start,
            "count": count,
            "positions": sum(lengths),
            "lengths": lengths,
            "players": players,
            "target_names": target_names,
            "play_seeds": [g.play_seed for g in games],
            "target_seeds": target_seeds,
            "history_offsets": history_offsets,
            "checkpoint_sha256": assignment["checkpoint_sha256"],
            "assignment": assignment,
            "recipe": recipe,
            "sha256": hashes,
        }
        immutable_json(
            directory / "manifest.json", {**record, "fingerprint": _fingerprint(record)}
        )
        with (bank / ".publish.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if destination.exists():
                already_committed()
                return
            starts = sorted(
                int(p.name) for p in destination.parent.iterdir() if p.name.isdecimal()
            )
            index = bisect_left(starts, start)
            if index < len(starts) and starts[index] < start + count:
                raise ValueError("Overlapping game assignments")
            if (
                index
                and starts[index - 1]
                + _manifest(_shard_dir(bank, starts[index - 1]))["count"]
                > start
            ):
                raise ValueError("Overlapping game assignments")
            directory.rename(destination)
            sync_directory(destination.parent)


def _write_payload(
    directory, games, resolved, auxiliary_targets, run_seed, players, target_names
):
    lengths = [
        int(sum(e.trainable for r in g.result.rounds for e in r.history[:-1]))
        for g in games
    ]
    positions = sum(lengths)
    dtype = _row_dtype(players, target_names)
    rows = np.lib.format.open_memmap(
        directory / "rows.npy", "w+", dtype=dtype, shape=(positions,)
    )
    offset = 0
    history_offsets = [0]
    target_seeds = []
    with (directory / "history.bin").open("wb") as history:
        for game, size in zip(games, lengths, strict=True):
            target_seed = (
                derive_game_seed(
                    run_seed, game.global_game_index, targets.AUXILIARY_SEED_STREAM
                )
                if resolved.entries
                else -1
            )
            target_seeds.append(target_seed)
            batch = targets.build_training_batch(
                game.result,
                resolved,
                **(auxiliary_targets or {}),
                seed=max(0, target_seed),
                game_index=game.global_game_index,
            )
            if len(batch) != size:
                raise ValueError(
                    "Generated target count differs from trainable decisions"
                )
            if size:
                section = rows[offset : offset + size]
                section["spatial"] = _pack_bits(batch.spatial_inputs)
                section["nonspatial"] = batch.non_spatial_inputs
                section["mask"] = _pack_bits(batch.action_masks)
                for name in target_names:
                    section[name] = batch.targets[name]
                offset += size
            _save_history(history, game)
            history_offsets.append(history.tell())
    rows.flush()
    del rows
    hashes = {}
    for name in ("rows.npy", "history.bin"):
        with (directory / name).open("rb") as stream:
            os.fsync(stream.fileno())
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return lengths, target_seeds, history_offsets, hashes


def iter_contiguous(bank: Path, *, start=0):
    """Follow published ranges from a known shard boundary, stopping at the first gap."""
    if type(start) is not int or start < 0:
        raise ValueError("A shard cursor must be a nonnegative integer")
    bank = Path(bank)
    while (directory := _shard_dir(bank, start)).is_dir():
        shard = _manifest(directory)
        yield shard
        start += shard["count"]


def contiguous(bank: Path, *, start=0) -> list[dict]:
    return list(iter_contiguous(bank, start=start))


def make_snapshot(
    bank: Path, path: Path, *, start=0, stop=None, window_positions=None
) -> dict:
    bank, path = Path(bank).resolve(), Path(path).resolve()
    header = _read(bank / "bank.json")
    entries = contiguous(bank)
    end = entries[-1]["start"] + entries[-1]["count"] if entries else 0
    stop = end if stop is None else stop
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= end:
        raise ValueError(
            f"Snapshot needs a nonempty contiguous game range in [0, {end})"
        )
    if window_positions is not None and (
        type(window_positions) is not int or window_positions < 1
    ):
        raise ValueError("window_positions must be a positive integer")
    requested_start = start
    chosen = []
    positions = 0
    models = Counter()
    target_names = None
    players = None
    for entry in reversed(entries):
        base = entry["start"]
        first, last = max(0, start - base), min(entry["count"], stop - base)
        if last <= first:
            continue
        lengths = entry["lengths"]
        included = last
        while included > first and (
            window_positions is None
            or positions + lengths[included - 1] <= window_positions
        ):
            included -= 1
            positions += lengths[included]
        if included < last:
            if entry["bank_id"] != header["bank_id"] or (
                target_names is not None
                and (
                    target_names != entry["target_names"] or players != entry["players"]
                )
            ):
                raise ValueError(
                    "Selected shards differ in bank identity or replay schema"
                )
            target_names, players = entry["target_names"], entry["players"]
            chosen.append(
                {
                    "start": base,
                    "fingerprint": entry["fingerprint"],
                    "checkpoint_sha256": entry["checkpoint_sha256"],
                    "first": included,
                    "last": last,
                    "row_start": sum(lengths[:included]),
                    "row_stop": sum(lengths[:last]),
                }
            )
            models[entry["checkpoint_sha256"]] += last - included
        if included > first:
            start = base + included
            break
    if not chosen:
        raise ValueError("The newest complete game exceeds the requested replay window")
    manifest = {
        "format": "skyjo-selfplay-snapshot",
        "version": 1,
        "bank_id": header["bank_id"],
        "requested_start": requested_start,
        "start": start,
        "stop": stop,
        "games": stop - start,
        "window_positions": window_positions,
        "positions": positions,
        "models": dict(models),
        "target_names": target_names,
        "players": players,
        "shards": list(reversed(chosen)),
    }
    manifest = {
        **manifest,
        "fingerprint": _fingerprint(manifest),
        "bank_path": os.path.relpath(bank, path.parent),
    }
    immutable_json(path, manifest)
    return manifest


class PositionReplay:
    """Decode and sample the common packed row layout for frozen replay views."""

    def read_rows(self, indices):
        indices = np.asarray(indices)
        if indices.ndim != 1 or (
            indices.size
            and (
                indices.dtype.kind not in "iu"
                or indices.min() < 0
                or indices.max() >= len(self)
            )
        ):
            raise IndexError("Snapshot row indices must be within its position range")
        indices = indices.astype(np.int64, copy=False)
        selected = self._packed_rows(indices)
        shape = observations.spatial_input_shape(self.players)
        spatial = np.unpackbits(selected["spatial"], axis=1, count=int(np.prod(shape)))
        mask = np.unpackbits(selected["mask"], axis=1, count=sj.MASK_SIZE)
        return batches.TrainingBatch(
            spatial.reshape(len(selected), *shape).astype(np.float32),
            selected["nonspatial"].copy(),
            mask.astype(np.float32),
            {n: selected[n].copy() for n in self.target_names},
        )

    batch_indices = read_rows

    def sample_batch(self, batch_size, *, rng):
        if batch_size < 1 or not len(self):
            raise ValueError(
                "Sampling requires a positive batch size and a nonempty snapshot"
            )
        return self.read_rows(rng.choice(len(self), size=batch_size, replace=True))


class SnapshotReplay(PositionReplay):
    """Uniform sampling from a frozen position index, with bounded open shard files."""

    def __init__(self, path: Path, *, map_cache=None):
        path = Path(path)
        self.metadata = _read(path)
        payload = dict(self.metadata)
        self.bank = path.parent / payload.pop("bank_path")
        if (
            payload.pop("fingerprint") != _fingerprint(payload)
            or payload["format"] != "skyjo-selfplay-snapshot"
            or payload["version"] != 1
        ):
            raise ValueError("Invalid snapshot fingerprint or format")
        if _read(self.bank / "bank.json")["bank_id"] != payload["bank_id"]:
            raise ValueError("Snapshot references another bank")
        self.players = payload["players"]
        self.target_names = tuple(payload["target_names"])
        self._parts = payload["shards"]
        self._ends = np.cumsum([s["row_stop"] - s["row_start"] for s in self._parts])
        self._game_ends = np.array([s["start"] + s["last"] for s in self._parts])
        self._dtype = _row_dtype(self.players, self.target_names)
        self._maps = OrderedDict() if map_cache is None else map_cache
        self._layouts = {}

    def __len__(self):
        return self.metadata["positions"]

    def _checked_manifest(self, part):
        manifest = _manifest(_shard_dir(self.bank, part["start"]))
        if (
            manifest["fingerprint"] != part["fingerprint"]
            or manifest["bank_id"] != self.metadata["bank_id"]
        ):
            raise ValueError("Snapshot shard identity changed")
        return manifest

    def _rows(self, part_index):
        part = self._parts[part_index]
        key = (self.bank, part["fingerprint"])
        if key not in self._maps:
            path = _shard_dir(self.bank, part["start"]) / "rows.npy"
            if part_index in self._layouts:
                offset, shape = self._layouts[part_index]
                array = np.memmap(
                    path, dtype=self._dtype, mode="r", offset=offset, shape=shape
                )
            else:
                manifest = self._checked_manifest(part)
                _verify_file(path, manifest["sha256"]["rows.npy"])
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if array.dtype != self._dtype or array.shape != (
                    manifest["positions"],
                ):
                    raise ValueError("Shard row layout differs from snapshot")
                self._layouts[part_index] = (array.offset, array.shape)
            self._maps[key] = array
            if len(self._maps) > MAX_OPEN_SHARDS:
                self._maps.popitem(last=False)
        self._maps.move_to_end(key)
        return self._maps[key]

    def _packed_rows(self, indices):
        parts = np.searchsorted(self._ends, indices, side="right")
        selected = np.empty(len(indices), dtype=self._dtype)
        for index in np.unique(parts):
            selection = parts == index
            offset = self._parts[index]["row_start"] - (
                self._ends[index - 1] if index else 0
            )
            selected[selection] = self._rows(index)[indices[selection] + offset]
        return selected

    def _game_location(self, global_game_index):
        if not self.metadata["start"] <= global_game_index < self.metadata["stop"]:
            raise IndexError("Game is outside this snapshot")
        part = self._parts[
            np.searchsorted(self._game_ends, global_game_index, side="right")
        ]
        return self._checked_manifest(part), global_game_index - part["start"]

    def game_provenance(self, global_game_index: int) -> dict:
        manifest, index = self._game_location(global_game_index)
        if "matchup_id" in manifest["assignment"]:
            from skyjo.experiments.faceoff_replay import game_provenance

            return game_provenance(self, global_game_index)
        return {
            "game_index": global_game_index,
            "play_seed": manifest["play_seeds"][index],
            "target_seed": manifest["target_seeds"][index],
            "checkpoint_sha256": manifest["checkpoint_sha256"],
            "positions": manifest["lengths"][index],
        }

    def read_game(self, global_game_index: int) -> GeneratedGame:
        manifest, index = self._game_location(global_game_index)
        start, end = manifest["history_offsets"][index : index + 2]
        path = _shard_dir(self.bank, manifest["start"]) / "history.bin"
        _verify_file(path, manifest["sha256"]["history.bin"])
        with path.open("rb") as stream:
            stream.seek(start)
            raw = stream.read(end - start)
        return _load_history(
            raw, global_game_index, manifest["play_seeds"][index], self.players
        )
