"""Experimental saved-state outcome audit; no online training or replay writes."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from skyjo.engine import game, symmetry, values
from skyjo.experiments.contestants import load_model
from skyjo.learning import batches, checkpoint, objectives, targets
from skyjo.search.configuration import SearchConfig

from .generation import generate
from .inference import Inference
from .state import pack, unpack

FIELDS = ("spatial_inputs", "non_spatial_inputs", "action_masks")
_WORKER = None


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def state_from_observation(spatial, nonspatial):
    table = np.zeros((8, 3, 4, 17), np.int16)
    table[:2] = spatial
    return game.Skyjo(
        nonspatial[:50].astype(np.int16),
        table,
        nonspatial[50:65].astype(np.int16),
        2,
        int(nonspatial[65]),
        countdown=None if nonspatial[66] < 0 else int(nonspatial[66]),
    )


def prepare(output: Path, parent: Path, replay: Path, *, seed: int) -> dict:
    """Select using observed features only; one position per distinct source game."""
    if (output / "protocol.json").exists():
        raise FileExistsError(
            "This experiment already has a protocol; use its next stage"
        )
    output.mkdir(parents=True, exist_ok=True)
    parent_data = checkpoint.decode_checkpoint(parent)
    trained_games = parent_data["progress"]["generated_games"]
    manifest_path = replay / "manifest.json"
    before = digest(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    arrays = {k: np.load(replay / f"{k}.npy", mmap_mode="r") for k in FIELDS}
    game_ids = np.load(replay / "game_indices.npy")
    offsets = np.load(replay / "game_offsets.npy")
    latest = manifest["generation_metadata"]["latest_generated_batch"]
    source_slots = np.arange(len(game_ids) - latest["game_count"], len(game_ids))
    if np.any(game_ids[source_slots] < trained_games):
        raise ValueError("Source games are not held out from the parent")
    eligible = []
    for slot in source_slots:
        a, b = offsets[slot : slot + 2]
        ns = arrays["non_spatial_inputs"][a:b]
        sp = arrays["spatial_inputs"][a:b]
        high_score = ns[:, game.GAME_SCORES : game.GAME_SCORES + 2].max(1)
        hidden = sp[..., game.FINGER_HIDDEN].sum((1, 2, 3))
        rows = np.flatnonzero((high_score >= 80) & (hidden <= 6)) + a
        if len(rows):
            eligible.append((slot, rows))
    if len(eligible) < 512:
        raise ValueError(f"Need 512 eligible distinct games; found {len(eligible)}")
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(eligible), 512, replace=False)
    slots = np.array([eligible[i][0] for i in selected])
    rows = np.array([rng.choice(eligible[i][1]) for i in selected])
    panel = {k: np.array(a[rows]) for k, a in arrays.items()}
    panel.update(source_row=rows, game_id=game_ids[slots], split=np.arange(512) >= 256)
    states = [
        state_from_observation(sp, ns)
        for sp, ns in zip(
            panel["spatial_inputs"], panel["non_spatial_inputs"], strict=True
        )
    ]
    encoded = batches.states_to_batch(states)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(encoded, name), panel[name])
    panel["packed"] = np.stack([pack(s) for s in states])
    for packed in panel["packed"]:
        np.testing.assert_array_equal(pack(unpack(packed)), packed)
    assert len(np.unique(panel["game_id"])) == 512
    if digest(manifest_path) != before:
        raise RuntimeError("Replay changed during extraction; repeat preparation")
    np.savez_compressed(output / "panel.npz", **panel)
    config = parent_data["configuration"]
    protocol = {
        "parent": str(parent.resolve()),
        "parent_sha256": digest(parent),
        "parent_progress": parent_data["progress"],
        "configuration": config,
        "replay": str(replay.resolve()),
        "source_manifest": manifest,
        "source_manifest_sha256": before,
        "panel_sha256": digest(output / "panel.npz"),
        "seed": seed,
        "rollout_seed": seed + 1,
        "train_positions": 256,
        "heldout_positions": 256,
        "train_continuations": 4,
        "heldout_continuations": 8,
        "eligible_games": len(eligible),
        "eligible_positions": sum(len(rows) for _, rows in eligible),
        "selection": "Uniform eligible games from latest generation, then one uniform eligible position/game. Maximum visible cumulative score >=80; total hidden cards <=6. No filtering on realized ending or winner.",
        "rollouts": "Frozen CP26, same search512/noise0.25/temperature0.25 at every decision, full game to termination. Independent environment/action/search RNG streams per continuation. No truncation or recursive branching.",
        "refit": {
            "paired_replicates": 4,
            "steps": [0, 4, 16, 64, 256],
            "primary_step": 64,
            "batch_size": 256,
            "learning_rate": 0.0001,
            "optimizer": "Restore parent Adam moments; retain its final learning rate, constant in both arms. No scheduler reset.",
            "targets": "Single uses continuation r for replicate r; mean4 uses all four. Both arms and all replicates use continuation0 policy and observed round auxiliary targets. All weights trainable; original loss weights.",
            "pairing": "Same initialization, optimizer, batch indices and Torch RNG within each pair. Four batch seeds and four distinct single-label draws. No selection of the best held-out checkpoint.",
            "evaluation": "Same 256 held-out games, eight new outcomes each. Primary comparison at64 updates, all scheduled checkpoints reported; paired game bootstrap after averaging replicate differences within each held-out position.",
        },
        "scope": "Late-game fixed-data diagnostic; not an online-learning, matched-generation-compute, or playing-strength experiment.",
    }
    write_json(output / "protocol.json", protocol)
    print(
        json.dumps(
            {
                k: protocol[k]
                for k in (
                    "eligible_games",
                    "eligible_positions",
                    "train_positions",
                    "heldout_positions",
                )
            }
        ),
        flush=True,
    )
    return protocol


def _initialize_worker(output: str):
    global _WORKER
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.nice(10)
    root = Path(output)
    protocol = json.loads((root / "protocol.json").read_text())
    parent = Path(protocol["parent"])
    if digest(parent) != protocol["parent_sha256"]:
        raise RuntimeError("Parent checkpoint changed")
    model = load_model(parent, device="cpu")
    inference = Inference(model, backend="native")
    panel = dict(np.load(root / "panel.npz"))
    player = protocol["configuration"]["player"]
    requests = [
        (i, j) for i in range(512) for j in range(8 if panel["split"][i] else 4)
    ]
    _WORKER = root, protocol, panel, player, requests, inference


def _rollout_shard(begin: int) -> dict:
    root, protocol, panel, player, requests, inference = _WORKER
    selected = requests[begin : begin + 16]
    states = [unpack(panel["packed"][i]) for i, _ in selected]
    started = time.perf_counter()
    games, timing = generate(
        inference,
        games=len(selected),
        concurrency=16,
        iterations=player["iterations"],
        config=SearchConfig(**player["search"]),
        temperature=player["temperature"],
        seed=protocol["rollout_seed"],
        first_index=begin,
        start_states=states,
    )
    resolved = objectives.resolve(protocol["configuration"]["auxiliary_objectives"])
    records = {
        k: []
        for k in (
            "value",
            "policy",
            *resolved.shapes(2),
            "final_scores",
            "decisions",
            "rounds",
            "play_seed",
        )
    }
    for generated, start in zip(games, states, strict=True):
        result = generated.result
        first = result.rounds[0].history[0]
        np.testing.assert_array_equal(pack(first.state), pack(start))
        outcome = np.roll(
            values.skyjo_to_game_state_value(result.rounds[-1].history[-1].state),
            -game.get_player(start),
        )
        expected = (
            (1 / len(result.winners)) if game.get_player(start) in result.winners else 0
        )
        assert outcome[0] == expected
        records["value"].append(outcome)
        records["policy"].append(
            symmetry.symmetrize_policy_target(start, first.training_policy)
        )
        summary = targets.terminal_summary(result.rounds[0].history[-1].state)
        for key, value in targets.auxiliary_targets(summary, start, resolved).items():
            records[key].append(value)
        records["final_scores"].append(result.final_scores)
        records["decisions"].append(sum(len(r.history) - 1 for r in result.rounds))
        records["rounds"].append(len(result.rounds))
        records["play_seed"].append(generated.play_seed)
    file = root / "rollouts" / f"shard_{begin:06d}.npz"
    np.savez_compressed(
        file,
        cases=np.array(selected, dtype=np.int64),
        **{k: np.stack(v) for k, v in records.items()},
    )
    report = {
        "begin": begin,
        "completions": len(selected),
        "seconds": time.perf_counter() - started,
        "decisions": int(sum(records["decisions"])),
        "native_verification": inference.verification,
        **timing,
    }
    write_json(file.with_suffix(".json"), report)
    return report


def rollouts(output: Path, *, workers: int = 2, pilot: bool = False):
    """Persist small resumable shards; pilot completions are reused by the full run."""
    (output / "rollouts").mkdir(parents=True, exist_ok=True)
    planned = range(0, 32 if pilot else 3072, 16)
    pending = [
        i for i in planned if not (output / "rollouts" / f"shard_{i:06d}.json").exists()
    ]
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(str(output),),
    ) as pool:
        futures = [pool.submit(_rollout_shard, i) for i in pending]
        for completed, future in enumerate(as_completed(futures), 1):
            result = future.result()
            result.update(
                shards_completed=completed,
                shards_planned=len(pending),
                wall_seconds=time.perf_counter() - started,
            )
            print(json.dumps(result), flush=True)
            write_json(output / "rollout-status.json", result)


def collect(output: Path):
    panel = dict(np.load(output / "panel.npz"))
    arrays = {}
    filled = np.zeros((512, 8), bool)
    for start in range(0, 3072, 16):
        shard = dict(np.load(output / "rollouts" / f"shard_{start:06d}.npz"))
        cases = shard.pop("cases")
        if filled[cases[:, 0], cases[:, 1]].any():
            raise ValueError("Duplicate continuation identity")
        filled[cases[:, 0], cases[:, 1]] = True
        for name, value in shard.items():
            if name not in arrays:
                arrays[name] = np.full((512, 8, *value.shape[1:]), np.nan, np.float64)
            arrays[name][cases[:, 0], cases[:, 1]] = value
    assert filled[:256, :4].all() and not filled[:256, 4:].any() and filled[256:].all()
    if len(np.unique(arrays["play_seed"][filled])) != 3072:
        raise ValueError("Duplicate rollout random seed")
    return panel, arrays


@torch.inference_mode()
def predictions(model, batch: batches.TrainingBatch) -> dict:
    model.eval()
    all_predictions = {}
    for begin in range(0, len(batch), 256):
        tensors = batches.to_tensors(batch[begin : begin + 256], device=model.device)
        result = model(
            tensors.spatial_inputs, tensors.non_spatial_inputs, tensors.action_masks
        )
        outputs = {
            "value": result.value,
            "policy": result.policy_logits.softmax(-1),
            **result.auxiliary_outputs,
        }
        for key, value in outputs.items():
            all_predictions.setdefault(key, []).append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in all_predictions.items()}


def interval(rows, *, seed=721, samples=4000) -> dict:
    rows = np.asarray(rows, dtype=float)
    if not len(rows):
        return {"n": 0}
    rng = np.random.default_rng(seed)
    means = rows[rng.integers(len(rows), size=(samples, len(rows)))].mean(1)
    return {
        "n": len(rows),
        "mean": float(rows.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def audit(output: Path) -> dict:
    torch.set_num_threads(1)
    panel, results = collect(output)
    protocol = json.loads((output / "protocol.json").read_text())
    model = load_model(Path(protocol["parent"]), device="cpu")
    batch = batches.TrainingBatch(*(panel[k] for k in FIELDS))
    predicted = predictions(model, batch)
    np.savez_compressed(output / "parent-predictions.npz", **predicted)
    y = results["value"][256:, :, 0]
    p = predicted["value"][256:, 0]
    mean, variance = y.mean(1), y.var(1, ddof=1)
    latent_error = (p - mean) ** 2 - variance / 8
    split_error = (p - y[:, :4].mean(1)) * (p - y[:, 4:].mean(1))
    bins = {}
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.00001)):
        selected = (p >= lo) & (p < hi)
        bins[f"value_{lo:g}_{min(hi, 1):g}"] = interval((mean - p)[selected])
    report = {
        "scope": protocol["scope"],
        "heldout_games": 256,
        "continuations": 3072,
        "parent_predicted_mean": float(p.mean()),
        "observed_mean": float(mean.mean()),
        "calibration_residual_observed_minus_predicted": interval(mean - p),
        "mixed_outcome_fraction": float((y.max(1) != y.min(1)).mean()),
        "single_label_conditional_variance": interval(variance),
        "estimated_mean4_label_conditional_variance": float(variance.mean() / 4),
        "mse_against_eight_outcome_mean": float(((p - mean) ** 2).mean()),
        "noise_corrected_value_mse": interval(latent_error),
        "independent_halves_value_error_product": interval(split_error),
        "calibration_bins": bins,
        "rollout_decisions_total": int(np.nansum(results["decisions"])),
        "rollout_decisions_median": float(np.nanmedian(results["decisions"])),
        "rollout_decisions_p90": float(np.nanquantile(results["decisions"], 0.9)),
        "multiple_round_continuation_fraction": float(
            (results["rounds"][np.isfinite(results["rounds"])] > 1).mean()
        ),
        "intervals": "Exploratory percentile bootstrap across distinct held-out source games. Noise correction estimates latent value error and may be negative at finite sample size.",
    }
    write_json(output / "audit.json", report)
    print(json.dumps(report), flush=True)
    return report
