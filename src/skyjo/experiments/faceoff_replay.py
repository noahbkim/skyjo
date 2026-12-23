"""Capture full evaluation games from both seats in the self-play replay format."""

from __future__ import annotations

import fcntl
import tempfile
from pathlib import Path

from skyjo.engine import game as sj
from skyjo.experiments import selfplay_bank as bank
from skyjo.learning import batches, objectives
from skyjo.simulation.jobs import GeneratedGame

ROLES = ("control", "variant")
AUXILIARIES = {"round_raw_score": 1.0, "round_doubled": 0.1}
TARGETS = {"mode": "observed", "samples": 32}


def initialize(directory, *, checkpoints: dict, settings: dict, expected_games: int):
    """Register a paired match. Game 2*i swaps seats with game 2*i+1."""
    if type(expected_games) is not int or expected_games < 2 or expected_games % 2:
        raise ValueError("A face-off needs complete seat-swapped pairs")
    if set(checkpoints) != set(ROLES) or any(
        not checkpoints[role].get("sha256") for role in ROLES
    ):
        raise ValueError("Both face-off checkpoint identities are required")
    matchup = {"checkpoints": checkpoints, "settings": settings}
    config = {
        "kind": "faceoff",
        "matchup_id": "faceoff:" + bank._fingerprint(matchup),
        **matchup,
        "expected_games": expected_games,
        "players": 2,
        "seed": int(settings.get("seed", 0)),
        "auxiliary_objectives": AUXILIARIES,
        "auxiliary_targets": TARGETS,
    }
    bank.initialize_bank(Path(directory), config)


def _header(directory):
    header = bank._read(directory / "bank.json")
    if header["config"].get("kind") != "faceoff":
        raise ValueError(f"Expected a face-off replay bank at {directory}")
    return header


def write_games(directory, games):
    """Atomically commit a contiguous range of (ordinal, deal seed, seat roles, GameResult)."""
    directory = Path(directory)
    header = _header(directory)
    config = header["config"]
    games = sorted(games, key=lambda row: row[0])
    if not games:
        raise ValueError("Cannot publish an empty range of face-off games")
    start = games[0][0]
    stop = start + len(games)
    if start < 0 or stop > config["expected_games"]:
        raise ValueError("Game range outside the registered face-off")
    generated = []
    for expected, (ordinal, seed, seats, result) in enumerate(games, start):
        if ordinal != expected or tuple(seats) != (
            ROLES if ordinal % 2 == 0 else ROLES[::-1]
        ):
            raise ValueError("Game IDs or seat roles differ from the face-off schedule")
        if not result.rounds or not sj.get_game_over(
            result.rounds[-1].history[-1].state
        ):
            raise ValueError("Only completed full games provide winner targets")
        if any(
            e.training_policy is None
            for r in result.rounds
            for e in r.history[:-1]
            if e.trainable
        ):
            raise ValueError(
                "Trainable face-off decisions require the search training policy"
            )
        generated.append(GeneratedGame(ordinal, int(seed), result))

    # The self-play writer checks a single checkpoint and derives one fresh seed per
    # game. Here the two seats have different actors and both games share a deal seed.
    # The row encoding, targets, history codec and snapshot reader are shared.
    resolved = objectives.resolve(AUXILIARIES)
    target_names = [*batches.CORE_TARGET_NAMES, *resolved.weights]
    run_seed = config["seed"]
    destination = bank._shard_dir(directory, start)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".pending-") as tmp:
        pending = Path(tmp) / "shard"
        pending.mkdir()
        lengths, seeds, offsets, hashes = bank._write_payload(
            pending, generated, resolved, TARGETS, run_seed, 2, target_names
        )
        manifest = {
            "bank_id": header["bank_id"],
            "start": start,
            "count": len(generated),
            "positions": sum(lengths),
            "lengths": lengths,
            "players": 2,
            "target_names": target_names,
            "play_seeds": [g.play_seed for g in generated],
            "target_seeds": seeds,
            "history_offsets": offsets,
            # The v1 snapshot schema groups games by this string. Use an explicit
            # matchup namespace so the pair is never mistaken for one actor SHA.
            "checkpoint_sha256": config["matchup_id"],
            "assignment": {
                "start": start,
                "count": len(generated),
                "matchup_id": config["matchup_id"],
            },
            "recipe": {
                "run_seed": run_seed,
                "auxiliary_objectives": AUXILIARIES,
                "auxiliary_targets": TARGETS,
            },
            "sha256": hashes,
        }
        manifest["fingerprint"] = bank._fingerprint(manifest)
        bank.immutable_json(pending / "manifest.json", manifest)
        with (directory / ".publish.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if destination.exists():
                if bank._manifest(destination) != manifest:
                    raise ValueError(f"Conflicting face-off replay at game {start}")
                return
            starts = sorted(
                int(p.name) for p in destination.parent.iterdir() if p.name.isdecimal()
            )
            earlier = [i for i in starts if i < start]
            if (
                earlier
                and earlier[-1]
                + bank._manifest(bank._shard_dir(directory, earlier[-1]))["count"]
                > start
                or any(start < i < stop for i in starts)
            ):
                raise ValueError("Overlapping face-off replay ranges")
            pending.rename(destination)
            bank.sync_directory(destination.parent)


def finalize(directory) -> Path:
    """Publish the training snapshot only after every scheduled pair is complete."""
    directory = Path(directory)
    config = _header(directory)["config"]
    expected = config["expected_games"]
    seeds = [
        seed
        for shard in bank.iter_contiguous(directory)
        for seed in shard["play_seeds"]
    ]
    if len(seeds) != expected or seeds[::2] != seeds[1::2]:
        raise ValueError("Incomplete face-off or mismatched seat-swapped deal seeds")
    path = directory / "snapshot.json"
    bank.make_snapshot(directory, path, start=0, stop=expected)
    return path


def game_provenance(snapshot, game_id: int) -> dict:
    """Identify each physical seat's actor; a decision's state specifies its seat."""
    if not isinstance(snapshot, bank.SnapshotReplay):
        snapshot = bank.SnapshotReplay(snapshot)
    config = _header(snapshot.bank)["config"]
    manifest, i = snapshot._game_location(game_id)
    return {
        "game_index": game_id,
        "play_seed": manifest["play_seeds"][i],
        "target_seed": manifest["target_seeds"][i],
        "positions": manifest["lengths"][i],
        "matchup_id": config["matchup_id"],
        "seats": list(ROLES if game_id % 2 == 0 else ROLES[::-1]),
        "checkpoints": config["checkpoints"],
        "settings": config["settings"],
    }
