"""Experimental paired refits: only full-game value labels differ within a pair."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from skyjo.learning import batches, checkpoint, learner, train

from .branch_probe import FIELDS, collect, digest, interval, predictions, write_json
from .continuation_audit import same


def training_batch(panel, outcomes, *, single: int | None):
    common = {
        name: outcomes[name][:, 0].astype(np.float32)
        for name in ("policy", "round_raw_score", "round_doubled")
    }
    common["value"] = (
        outcomes["value"][:, single]
        if single is not None
        else outcomes["value"][:, :4].mean(1)
    ).astype(np.float32)
    return batches.TrainingBatch(*(panel[k] for k in FIELDS), common)


def fit(output: Path) -> dict:
    torch.set_num_threads(1)
    panel, outcomes = collect(output)
    protocol = json.loads((output / "protocol.json").read_text())
    settings = protocol["refit"]
    parent_path = Path(protocol["parent"])
    if digest(parent_path) != protocol["parent_sha256"]:
        raise ValueError("Parent checkpoint changed")
    parent = checkpoint.decode_checkpoint(parent_path)
    configuration = parent["configuration"]
    target_mean = training_batch(panel, outcomes, single=None)[:256]
    test = batches.TrainingBatch(*(panel[k][256:] for k in FIELDS))
    evidence = output / "refits"
    evidence.mkdir(exist_ok=True)
    started = time.perf_counter()
    final_step = max(settings["steps"])
    for replicate in range(settings["paired_replicates"]):
        pair_seed = protocol["seed"] + 1000 + replicate
        rng = np.random.default_rng(pair_seed)
        indices = rng.integers(256, size=(final_step, settings["batch_size"]))
        index_hash = hashlib.sha256(indices.tobytes()).hexdigest()
        single = training_batch(panel, outcomes, single=replicate)[:256]
        for key in single.targets:
            if key != "value":
                np.testing.assert_array_equal(
                    single.targets[key], target_mean.targets[key]
                )
        for arm, dataset in (("single", single), ("mean4", target_mean)):
            prefix = evidence / f"pair{replicate}-{arm}"
            if prefix.with_suffix(".json").exists():
                continue
            active = learner.Learner.create(
                configuration["model"],
                players=2,
                device="cpu",
                seed=pair_seed,
                learn_rate=settings["learning_rate"],
                auxiliary_objectives=configuration["auxiliary_objectives"],
                value_scale=configuration["training"]["loss"]["value_scale"],
                policy_scale=configuration["training"]["loss"]["policy_scale"],
            )
            progress = checkpoint.restore_checkpoint(
                copy.deepcopy(parent),
                model=active.model,
                optimizer=active.optimizer,
                sampling_rng=active.sampling_rng,
            )
            assert same(active.model.state_dict(), parent["model_state_dict"])
            assert same(active.optimizer.state_dict(), parent["optimizer_state_dict"])
            assert all(
                g["lr"] == settings["learning_rate"]
                for g in active.optimizer.param_groups
            )
            saved_config = copy.deepcopy(configuration)
            saved_config.setdefault("execution", {}).update(
                device="cpu", workers=1, threads_per_worker=1
            )
            saved_config["training"]["learn_rate"] = settings["learning_rate"]
            saved_config["training"]["learn_rate_final"] = settings["learning_rate"]
            saved_config["branch_probe"] = {
                "protocol": str(output / "protocol.json"),
                "arm": arm,
                "replicate": replicate,
                "fixed_data": True,
                "batch_seed": pair_seed,
                "batch_indices_sha256": index_hash,
            }
            torch.manual_seed(pair_seed)
            measurements, saved_predictions = [], {}
            last_losses = None
            for step in range(final_step + 1):
                if step in settings["steps"]:
                    test_pred = predictions(active.model, test)
                    train_pred = predictions(active.model, dataset)
                    for name, prediction in test_pred.items():
                        saved_predictions[f"step{step:03d}_{name}"] = prediction
                    saved_predictions[f"step{step:03d}_train_value"] = train_pred[
                        "value"
                    ]
                    measurements.append(
                        {
                            "step": step,
                            "train_value_mse": float(
                                np.mean(
                                    (train_pred["value"] - dataset.targets["value"])
                                    ** 2
                                )
                            ),
                            "previous_step_losses": last_losses,
                        }
                    )
                    print(
                        json.dumps(
                            {
                                "pair": replicate,
                                "arm": arm,
                                "step": step,
                                "wall_seconds": time.perf_counter() - started,
                            }
                        ),
                        flush=True,
                    )
                if step in (settings["primary_step"], final_step):
                    destination = (
                        prefix.with_suffix(".pth")
                        if step == final_step
                        else prefix.with_name(f"{prefix.name}-step{step:03d}.pth")
                    )
                    checkpoint.save_checkpoint(
                        destination,
                        model=active.model,
                        optimizer=active.optimizer,
                        configuration=saved_config,
                        progress=replace(
                            progress,
                            optimizer_steps=progress.optimizer_steps + step,
                            sampled_positions=progress.sampled_positions
                            + step * settings["batch_size"],
                            trained_positions=progress.trained_positions
                            + step * settings["batch_size"],
                        ),
                        sampling_rng=active.sampling_rng,
                    )
                if step == final_step:
                    break
                _, last_losses = train.train_step(
                    active.model,
                    dataset[indices[step]],
                    active.loss_function,
                    active.optimizer,
                )
            np.savez_compressed(prefix.with_suffix(".npz"), **saved_predictions)
            write_json(
                prefix.with_suffix(".json"),
                {
                    "replicate": replicate,
                    "arm": arm,
                    "seed": pair_seed,
                    "batch_indices_sha256": index_hash,
                    "parent_restoration_exact": True,
                    "measurements": measurements,
                    "checkpoint_sha256": digest(prefix.with_suffix(".pth")),
                },
            )
    return summarize(output)


def summarize(output: Path) -> dict:
    _, outcomes = collect(output)
    protocol = json.loads((output / "protocol.json").read_text())
    settings = protocol["refit"]
    reference = outcomes["value"][256:, :, 0].mean(1)
    noise_floor = outcomes["value"][256:, :, 0].var(1, ddof=1) / 8
    base = np.load(output / "parent-predictions.npz")
    parent_value = base["value"][256:, 0]
    parent_error = (parent_value - reference) ** 2
    records = {}
    for arm in ("single", "mean4"):
        records[arm] = [
            dict(np.load(output / "refits" / f"pair{r}-{arm}.npz"))
            for r in range(settings["paired_replicates"])
        ]
    for r in range(settings["paired_replicates"]):
        a, b = [
            json.loads((output / "refits" / f"pair{r}-{arm}.json").read_text())
            for arm in ("single", "mean4")
        ]
        assert a["batch_indices_sha256"] == b["batch_indices_sha256"]
        for arm in records:
            np.testing.assert_array_equal(
                records[arm][r]["step000_value"], base["value"][256:]
            )
    curve = []
    for step in settings["steps"]:
        point = {"step": step}
        errors = {}
        for arm, arm_records in records.items():
            preds = np.stack([d[f"step{step:03d}_value"][:, 0] for d in arm_records])
            errors[arm] = (preds - reference[None]) ** 2
            policy = np.stack([d[f"step{step:03d}_policy"] for d in arm_records])
            parent_policy = base["policy"][256:][None]
            policy_tv = np.abs(policy - parent_policy).sum(-1) / 2
            point[arm] = {
                "mse_vs_eight_outcome_mean": float(errors[arm].mean()),
                "noise_corrected_value_mse": float((errors[arm] - noise_floor).mean()),
                "delta_mse_vs_parent": interval((errors[arm] - parent_error).mean(0)),
                "policy_total_variation_vs_parent": float(policy_tv.mean()),
                "per_replicate_mse": errors[arm].mean(1).tolist(),
            }
        point["mean4_minus_single_mse"] = interval(
            (errors["mean4"] - errors["single"]).mean(0)
        )
        point["per_replicate_mean4_minus_single"] = (
            (errors["mean4"] - errors["single"]).mean(1).tolist()
        )
        curve.append(point)
    summary = {
        "scope": protocol["scope"],
        "primary_step": settings["primary_step"],
        "parent_mse_vs_eight_outcome_mean": float(parent_error.mean()),
        "parent_noise_corrected_value_mse": float((parent_error - noise_floor).mean()),
        "curve": curve,
        "primary": next(p for p in curve if p["step"] == settings["primary_step"]),
        "interpretation": "Negative mean4-minus-single MSE favors averaging. Repeated fits share the same state bank and averaged labels: confidence intervals resample256 source games after averaging four paired differences, not1024 independent observations. These intervals do not estimate variation across newly sampled training sets. No gameplay or equal-generation-compute conclusion.",
    }
    write_json(output / "refit-summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary
