"""Status: manual
Purpose: Rebuild v1 from the protected CP13 test snapshot on the research machine.
"""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import typer

from experiments.endgame_validation.oracle import (
    MAX_HIDDEN,
    credit_units,
    draw_take_counts,
    placement_counts,
)
from experiments.skyjo_auxiliary.endings import is_final_placement
from skyjo.engine import game
from skyjo.experiments.replay_pool import PoolReplay
from skyjo.experiments.selfplay_bank import SnapshotReplay
from skyjo.simulation.jobs import derive_game_seed
from skyjo.simulation.recording import state_to_dict

ROOT = Path(__file__).resolve().parents[2]
SPLITS = Path(".runs/cp13-three-arm-20261206/snapshots")
ONLINE = Path(".runs/cp13-online-aux-20261206")
POOL = Path(
    ".runs/competitive-replay-20261206/cp13-cp14-baseline-cp14-full-aux-cp15-arena.json"
)
TEST_ID = "1e8c59602547b16276e4823f4d9d7cc3a8a302b168d14fc41853fa1808ddfbe1"


def snapshot_seeds(replay, ranges=None):
    meta = replay.metadata
    domains = [meta] if ranges is None else ranges
    seeds = []
    for shard in meta["shards"]:
        base = shard["start"]
        source = replay._checked_manifest(shard)["play_seeds"]
        for span in domains:
            first = max(shard["first"], span["start"] - base)
            last = min(shard["last"], span["stop"] - base)
            if first < last:
                seeds.extend(source[first:last])
    return seeds


def verify_splits(replay):
    meta = replay.metadata
    seeds = snapshot_seeds(replay)
    reserved = set(seeds)
    if (
        meta["fingerprint"] != TEST_ID
        or meta["players"] != 2
        or (meta["start"], meta["stop"], len(seeds), len(reserved))
        != (9216, 10240, 1024, 1024)
    ):
        raise ValueError("Unexpected test split")
    checks = {}

    def check(name, candidates):
        if not reserved.isdisjoint(candidates):
            raise ValueError(f"Held-out deal in {name}")
        checks[name] = len(candidates)

    for split in ("train", "tune"):
        check(
            f"teacher_{split}",
            snapshot_seeds(SnapshotReplay(ROOT / SPLITS / f"{split}.json")),
        )
    boundary = json.loads((ROOT / ONLINE / "boundary.json").read_bytes())
    config = Path(boundary["config"])
    if hashlib.sha256(config.read_bytes()).hexdigest() != boundary["config_sha256"]:
        raise ValueError("Inherited configuration hash changed")
    base = json.loads(config.read_bytes())["seed"]
    stop = boundary["continuation_state"]["next_game_index"]
    check(
        "parent_lineage_seed_prefix", [derive_game_seed(base, i) for i in range(stop)]
    )
    history = Path(boundary["replay"]) / "play_seeds.npy"
    if (
        hashlib.sha256(history.read_bytes()).hexdigest()
        != boundary["replay_members"]["play_seeds.npy"]
    ):
        raise ValueError("Inherited replay seed hash changed")
    check("inherited_replay", np.load(history, allow_pickle=False).tolist())
    check(
        "shared_CP14_fit", snapshot_seeds(SnapshotReplay(boundary["shared_snapshot"]))
    )
    for arm in ("baseline", "full-aux"):
        path = ROOT / ONLINE / "branches" / arm / "generation/snapshot.json"
        check(f"CP15_{arm}_generation", snapshot_seeds(SnapshotReplay(path)))
    pool = PoolReplay(ROOT / POOL).metadata
    if TEST_ID not in [s["fingerprint"] for s in pool["exclude"]]:
        raise ValueError("Training pool does not reserve the test split")
    for src in pool["sources"]:
        leaf = SnapshotReplay(ROOT / POOL.parent / src["path"])
        selected = snapshot_seeds(leaf, src["ranges"])
        if len(selected) != src["games"]:
            raise ValueError("Training pool range mismatch")
        check(f"pool/{src['path']}", selected)
    return seeds, {
        "overlaps": 0,
        "compared_games": checks,
        "pool": str(POOL),
        "pool_fingerprint": pool["fingerprint"],
        "lineage_run_seed": base,
    }


def case_record(entry, counts, phase, game_id, play_seed, round_index, entry_index):
    state = entry.state
    legal = np.flatnonzero(game.actions(state))
    if (
        entry.action not in legal
        or counts.shape != (len(legal), 4)
        or counts[:, 3].any()
    ):
        raise ValueError("Incomplete terminal labels")
    units = credit_units(counts)
    return {
        "id": f"{game_id}/{round_index}/{entry_index}",
        "game_id": game_id,
        "deal_seed": play_seed,
        "round_index": round_index,
        "entry_index": entry_index,
        "actor_seat": game.get_player(state),
        "phase": phase,
        "hidden": int(game.get_table(state)[..., game.FINGER_HIDDEN].sum()),
        "scores_before_round": game.get_game_scores(state).tolist(),
        "legal_actions": legal.tolist(),
        "outcome_counts": counts[:, :3].tolist(),
        "assignments_per_action": int(counts[0].sum()),
        "optimal_actions": legal[units == units.max()].tolist(),
        "played_action": int(entry.action),
        "choice_matters": bool(np.ptp(units)),
        "state": state_to_dict(state),
    }


def collect(replay, seeds):
    rows, counts = [], Counter()
    for game_id, seed in enumerate(seeds, replay.metadata["start"]):
        played = replay.read_game(game_id)
        rounds = played.result.rounds
        history = rounds[-1].history
        if played.play_seed != seed or max(played.result.final_scores) < 100:
            raise ValueError("Source identity or terminal outcome mismatch")
        counts["games"] += 1
        counts["rounds"] += len(rounds)
        # Any earlier observed round has a witness that it can continue.
        entry = history[-2]
        state = entry.state
        if not is_final_placement(state):
            counts["other_final_phase"] += 1
            continue
        hidden = int(game.get_table(state)[..., game.FINGER_HIDDEN].sum())
        if hidden > MAX_HIDDEN or state.deck.sum() < hidden:
            counts["hidden_limit_or_recycling"] += 1
            continue
        labels = placement_counts(state)
        if labels[:, 3].any():
            counts["placement_can_continue"] += 1
            continue
        phase = (
            "place_after_draw"
            if game.get_action(state) == game.ACTION_FLIP_OR_REPLACE
            else "place_after_take"
        )
        loc = (game_id, seed, len(rounds) - 1)
        placement = case_record(entry, labels, phase, *loc, len(history) - 2)
        # The observed result must have positive probability under its played action.
        score, other = np.roll(played.result.final_scores, -placement["actor_seat"])
        outcome = 0 if score < other else (1 if score == other else 2)
        i = placement["legal_actions"].index(entry.action)
        if labels[i, outcome] == 0:
            raise ValueError(f"Impossible recorded result at {placement['id']}")
        previous = history[-3]
        if game.get_action(previous.state) != game.ACTION_DRAW_OR_TAKE:
            raise ValueError("Unexpected predecessor of final placement")
        earlier = draw_take_counts(previous.state)
        if earlier is not None:
            rows.append(
                case_record(previous, earlier, "draw_or_take", *loc, len(history) - 3)
            )
            counts["draw_or_take"] += 1
        rows.append(placement)
        counts[phase] += 1
    return rows, dict(counts)


def build(output: Path):
    """Create a new dataset directory; source deals and the v1 contract are fixed."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    replay = SnapshotReplay(ROOT / SPLITS / "test.json")
    seeds, checks = verify_splits(replay)
    rows, counts = collect(replay, seeds)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Missing or duplicate positions")
    encoded = b"".join(
        (json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n").encode()
        for r in rows
    )
    packed = gzip.compress(encoded, mtime=0)
    manifest = {
        "format": "skyjo-exact-endgames-v1",
        "role": "evaluation only, exclude entire source deals from fitting",
        "source": str(SPLITS / "test.json"),
        "snapshot_fingerprint": TEST_ID,
        "generating_checkpoints": replay.metadata["models"],
        "game_start": 9216,
        "game_stop": 10240,
        "reserved_deal_seeds": seeds,
        "holdout_checks": checks,
        "max_hidden": MAX_HIDDEN,
        "collection": counts,
        "positions": len(rows),
        "distinct_deals": len({r["deal_seed"] for r in rows}),
        "choice_sensitive_positions": sum(r["choice_matters"] for r in rows),
        "positions_file": "positions.jsonl.gz",
        "sha256_uncompressed": hashlib.sha256(encoded).hexdigest(),
        "sha256_compressed": hashlib.sha256(packed).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "v1"
        stage.mkdir()
        (stage / manifest["positions_file"]).write_bytes(packed)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    return manifest


if __name__ == "__main__":
    typer.run(build)
