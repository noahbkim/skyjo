"""Verify the frozen B9 vs B3 archive and the training deal exclusions."""

import hashlib
import json
from pathlib import Path

from skyjo.experiments.selfplay_bank import SnapshotReplay

RUNS = Path(__file__).resolve().parents[2] / ".runs"
MATCH = RUNS / "b9-vs-b3-512-20261220"
FIRST_BLOCK = 16  # The separate clear-value study used blocks 0 through 15.
RESULTS = "5026f3b60ce79f0f8bcad72461c53fd93df2d01b4c44e390531eaae9fa375ad0"
SHARDS = "e8db2c3a71ba162519acff0e8bd2f6d3cde0c0542b7e2d033bae0e17b2301f96"


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Source digest changed at {path}")
    return json.loads(raw)


def check_training(reserved):
    pooled = []
    for item in checked(RUNS / "cp25-pooled-d-20261214/shards.json", SHARDS):
        part = checked(Path(item["folder"]) / "manifest.json", item["manifest"])
        pooled.extend(part["play_seeds"])
    if (len(pooled), len(set(pooled))) != (99440, 79960):
        raise ValueError("Incomplete pooled training inventory")
    seeds = set(pooled)
    schedules = {}
    for study in ("branch-20h-20261218", "branch-48h-20261219"):
        path = RUNS / study / "schedule.json"
        digest = path.with_suffix(".sha256").read_text().strip()
        plan = checked(path, digest)
        schedules[study] = digest
        for mode in ("pilot", "study"):
            for update in plan[mode]["updates"]:
                seeds.update(update["deals"])
    overlap = seeds.intersection(reserved)
    if overlap:
        raise ValueError(f"Training deal in validation set: {min(overlap)}")
    return {
        "pooled_shards_sha256": SHARDS,
        "pooled_games": len(pooled),
        "pooled_deals": len(set(pooled)),
        "branch_schedules_sha256": schedules,
        "distinct_deals_including_planned_updates": len(seeds),
        "overlap": 0,
    }


def source():
    result = checked(MATCH / "results.json", RESULTS)
    schedule = checked(MATCH / "schedule.json", result["schedule"])
    blocks = schedule["blocks"]
    all_seeds = [seed for block in blocks for seed in block["deals"]]
    if (result["state"], len(blocks), len(set(all_seeds)), len(all_seeds)) != (
        "completed",
        104,
        3328,
        3328,
    ):
        raise ValueError("Incomplete or duplicated faceoff deals")
    reserved = [s for block in blocks[FIRST_BLOCK:] for s in block["deals"]]
    metadata = {
        "match": MATCH.name,
        "results_sha256": RESULTS,
        "schedule_sha256": result["schedule"],
        "checkpoints": {k: v["sha256"] for k, v in schedule["checkpoints"].items()},
        "first_block": FIRST_BLOCK,
        "reserved_deal_seeds": reserved,
        "holdout_checks": check_training(reserved),
    }

    def games():
        for block in range(FIRST_BLOCK, len(blocks)):
            path = MATCH / f"g06/arena/search/block-{block:03}/replay/snapshot.json"
            checked(path, result["verified"][block]["replay/snapshot.json"])
            replay = SnapshotReplay(path)
            seeds = blocks[block]["deals"]
            if replay.players != 2 or replay.metadata["games"] != 2 * len(seeds):
                raise ValueError("Incomplete two-player block")
            for i, seed in enumerate(seeds):
                # Balance source seats without duplicating nearly identical games.
                index = 2 * i + i % 2
                for j in (2 * i, 2 * i + 1):
                    info = replay.game_provenance(j)
                    if (
                        info["play_seed"] != seed
                        or info["checkpoints"] != schedule["checkpoints"]
                    ):
                        raise ValueError("Wrong deal or checkpoint")
                played = replay.read_game(index)
                if played.play_seed != seed or max(played.result.final_scores) < 100:
                    raise ValueError("Incomplete source history")
                yield block, played

    return metadata, games()
