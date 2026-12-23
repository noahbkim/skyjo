"""Train on immutable self-play snapshots and publish each completed fit atomically."""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import time
from fractions import Fraction
from pathlib import Path

import torch

from skyjo.learning import checkpoint, models, objectives, train
from skyjo.learning.learner import Learner

from . import contestants, experiment_config, selfplay_bank
from .replay_pool import open_training_replay
from .runs import _atomic_json, file_digest


def _learner_recipe(path, explicit_checkpoint):
    """Resolve inherited learner settings without opening a historical replay or actor."""
    supplied, _ = experiment_config.configuration_sources(path)
    fields = (
        "seed",
        "players",
        "model",
        "training",
        "auxiliary_objectives",
        "execution",
    )
    inactive = (experiment_config.DEFAULTS.keys() - fields) | {"derived"}
    learner = {key: value for key, value in supplied.items() if key not in inactive}
    # Snapshot and bank commands supply the entire fit budget. Historical recipes
    # may also describe a prefit and what happened when a bounded FIFO filled.
    for section, unused in (
        (
            "training",
            {"prefit_steps", "prefit_checkpoint_steps", "replay_ratio_after_fill"},
        ),
        ("execution", {"workers", "debug"}),
    ):
        if isinstance(learner.get(section), dict):
            learner[section] = {
                k: v for k, v in learner[section].items() if k not in unused
            }
    resolved = experiment_config.resolve_configuration(
        learner, base_directory=path.parent
    )
    config = {name: resolved[name] for name in fields}
    resume, bootstrap = (
        supplied.get("initial_checkpoint"),
        supplied.get("bootstrap_checkpoint"),
    )
    if bootstrap and (resume or explicit_checkpoint):
        raise ValueError("Choose one initial checkpoint or weights-only bootstrap")
    if (
        resume
        and explicit_checkpoint
        and Path(resume) != Path(explicit_checkpoint).resolve()
    ):
        raise ValueError("Starting checkpoints in arguments and config differ")
    source = bootstrap or explicit_checkpoint or resume
    return config, Path(source).resolve() if source else None, bool(bootstrap)


def _starting_identity(recipe_path, source, weights_only):
    """Keep the pinned identity when the parent is archived after the first fit."""
    if recipe_path.exists():
        prior = json.loads(recipe_path.read_text())
        binding = {
            name: prior[name]
            for name in ("initial_checkpoint", "initial_sha256", "weights_only")
        }
        if source is None:
            saved = binding["initial_checkpoint"]
            return Path(saved) if saved else None, binding
        if (
            binding["initial_checkpoint"] is None
            or weights_only != binding["weights_only"]
        ):
            raise ValueError(
                "Starting checkpoint mode differs from the saved fit recipe"
            )
        # Permit a moved input with the same identity. A durable learner checkpoint
        # supersedes the original parent; only a fresh start needs to open it.
        if (
            str(source) != binding["initial_checkpoint"]
            and source.exists()
            and file_digest(source) != binding["initial_sha256"]
        ):
            raise ValueError("Replacement starting checkpoint has different content")
        return source, binding
    return source, {
        "initial_checkpoint": str(source) if source else None,
        "initial_sha256": file_digest(source) if source else None,
        "weights_only": weights_only,
    }


def _flush(path):
    with path.open("rb") as stream:
        os.fsync(stream.fileno())
    selfplay_bank.sync_directory(path.parent)


def _wait_for_boundary(
    bank, output, latest, every_games, every_positions, poll_seconds
):
    """Wait for the first qualifying whole game, reading each newly committed shard once."""
    start = latest.get("consumed_games", 0)
    next_shard = latest.get("next_shard", 0)
    fresh_positions = 0
    while True:
        if (
            latest
            and json.loads((bank / "bank.json").read_text())["bank_id"]
            != latest["bank_id"]
        ):
            raise ValueError("Bank identity changed after the prior fit")
        for shard in selfplay_bank.iter_contiguous(bank, start=next_shard):
            base, count = shard["start"], shard["count"]
            next_shard = base + count
            for index in range(max(0, start - base), count):
                stop = base + index + 1
                fresh_positions += shard["lengths"][index]
                if (every_games is not None and stop - start >= every_games) or (
                    every_positions is not None and fresh_positions >= every_positions
                ):
                    return (
                        stop,
                        fresh_positions,
                        base if stop < next_shard else next_shard,
                    )
        _atomic_json(
            output / "progress.json",
            {
                "status": "waiting",
                "fit_index": latest.get("fits", 0) + 1,
                "consumed_games": start,
                "consumed_positions": latest.get("consumed_positions", 0),
                "available_fresh_games": max(0, next_shard - start),
                "available_fresh_positions": fresh_positions,
            },
        )
        time.sleep(poll_seconds)


def _budget(start_positions, new_positions, ratio, batch_size):
    """Subtract cumulative entitlements so fractional sample budgets survive boundaries."""
    steps_per_position = Fraction(str(ratio)) / batch_size
    return int((start_positions + new_positions) * steps_per_position) - int(
        start_positions * steps_per_position
    )


def _restore(learner, source, configuration, *, weights_only=False):
    source_config = source["configuration"]
    model, source_heads = contestants.checkpoint_model_settings(source_config)
    saved_model = models.resolve(model)
    configured_model = dict(configuration["model"])
    for settings in (saved_model, configured_model):
        settings.pop("value_initialization")
    if (
        saved_model != configured_model
        or source_config["players"] != configuration["players"]
        or objectives.resolve(source_heads).weights.keys()
        != set(configuration["auxiliary_objectives"])
    ):
        raise ValueError(
            "Starting checkpoint model or auxiliary heads differ from config"
        )
    if weights_only:
        checkpoint.restore_checkpoint(source, model=learner.model, restore_rng=False)
        return checkpoint.TrainingProgress()
    progress = checkpoint.restore_checkpoint(
        source,
        model=learner.model,
        optimizer=learner.optimizer,
        sampling_rng=learner.sampling_rng,
    )
    mps_rng = source.get("continuation_state", {}).get("mps_rng")
    if learner.model.device.type == "mps" and mps_rng is not None:
        torch.mps.set_rng_state(mps_rng)
    return progress


def _save(path, learner, configuration, progress, job, step, metrics):
    state = {"fit": job, "step": step, "metrics": metrics}
    if learner.model.device.type == "mps":
        state["mps_rng"] = torch.mps.get_rng_state()
    staging = path.with_suffix(".pending")
    checkpoint.save_checkpoint(
        staging,
        model=learner.model,
        optimizer=learner.optimizer,
        configuration=configuration,
        sampling_rng=learner.sampling_rng,
        progress=progress,
        continuation_state=state,
    )
    with staging.open("rb") as stream:
        os.fsync(stream.fileno())
    staging.replace(path)
    selfplay_bank.sync_directory(path.parent)


def _run_fit(
    output, configuration, job, replay, source_path, weights_only, recovery_steps
):
    missing = {"policy", "value", *configuration["auxiliary_objectives"]} - set(
        replay.target_names
    )
    if replay.players != configuration["players"] or missing:
        raise ValueError(
            f"Incompatible snapshot players or missing targets: {sorted(missing)}"
        )

    index, steps = job["fit_index"], job["steps"]
    final = output / "checkpoints" / f"fit-{index:06d}.pth"
    recovery = output / "recovery.pth"
    learner = Learner.from_configuration(configuration, seed=configuration["seed"])
    progress = checkpoint.TrainingProgress()
    step = 0
    metrics = {"loss_sums": {}, "fit_seconds": 0.0, "gradient_scales": {}}
    # A kill after writing the completed checkpoint but before publishing it
    # requires only the remaining publication. An earlier recovery belongs
    # to its own completed fit and can be ignored.
    candidate = final if final.exists() else recovery
    saved = checkpoint.decode_checkpoint(candidate) if candidate.exists() else None
    if saved is not None and saved["continuation_state"]["fit"]["fit_index"] == index:
        saved_state = saved["continuation_state"]
        if saved_state["fit"] != job:
            raise ValueError("Recovery checkpoint does not match the frozen fit")
        if candidate == final and saved_state["step"] != steps:
            raise ValueError("Completed checkpoint has incomplete optimizer progress")
        progress = _restore(learner, saved, configuration)
        step, metrics = saved_state["step"], saved_state["metrics"]
    elif final.exists():
        raise ValueError("Completed checkpoint belongs to another fit")
    elif source_path is not None:
        with source_path.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != job["parent_sha256"]
            ):
                raise ValueError("Starting checkpoint content changed before fitting")
            stream.seek(0)
            progress = _restore(
                learner,
                checkpoint.decode_checkpoint(stream),
                configuration,
                weights_only=weights_only,
            )

    training = configuration["training"]
    rate = training["learn_rate"]
    batch_size = training["batch_size"]
    final_rate = training["learn_rate_final"]
    schedule = (
        train.CosineLearningRate(rate, final_rate) if final_rate is not None else None
    )
    _atomic_json(output / "progress.json", {**job, "status": "training", "step": step})
    if steps and not replay.metadata["positions"]:
        raise ValueError(
            "Cannot fit optimizer steps on a snapshot with zero retained positions"
        )
    batch_losses = metrics["loss_sums"]
    if not final.exists():
        started = time.perf_counter()
        for offset in range(step, steps):
            for group in learner.optimizer.param_groups:
                group["lr"] = schedule.at_step(offset, steps) if schedule else rate
            batch = replay.sample_batch(batch_size=batch_size, rng=learner.sampling_rng)
            _, losses = train.train_step(
                learner.model,
                batch,
                learner.loss_function,
                learner.optimizer,
                gradient_scales=metrics["gradient_scales"]
                if training["gradient_diagnostic"] and offset == 0
                else None,
            )
            for name, value in losses.items():
                batch_losses[name] = batch_losses.get(name, 0.0) + float(value)
            progress = dataclasses.replace(
                progress,
                optimizer_steps=progress.optimizer_steps + 1,
                sampled_positions=progress.sampled_positions + batch_size,
                trained_positions=progress.trained_positions + batch_size,
            )
            step = offset + 1
            if step < steps and step % recovery_steps == 0:
                metrics["fit_seconds"] += time.perf_counter() - started
                _save(recovery, learner, configuration, progress, job, step, metrics)
                _atomic_json(
                    output / "progress.json",
                    {**job, "status": "training", "step": step},
                )
                started = time.perf_counter()
        metrics["fit_seconds"] += time.perf_counter() - started
        progress = dataclasses.replace(progress, iteration=progress.iteration + 1)
        _save(final, learner, configuration, progress, job, steps, metrics)
    record = {
        **job,
        "fits": index,
        "step": steps,
        "status": "complete",
        "checkpoint": str(final.relative_to(output)),
        "sha256": file_digest(final),
        "optimizer_steps": progress.optimizer_steps,
        "sampled_positions": progress.sampled_positions,
        "fit_sampled_positions": steps * batch_size,
        "learn_rate_start": rate if steps else None,
        "learn_rate_end": learner.optimizer.param_groups[0]["lr"] if steps else None,
        "fit_seconds": metrics["fit_seconds"],
        "gradient_scales": metrics["gradient_scales"],
        "mean_losses": {name: total / steps for name, total in batch_losses.items()},
    }
    selfplay_bank.immutable_json(output / "fits" / f"{index:06d}.json", record)
    # This file is the commit point for BOTH the actor pointer and the data cursor.
    _atomic_json(output / "published.json", record)
    _flush(output / "published.json")
    _atomic_json(output / "progress.json", record)
    recovery.unlink(missing_ok=True)
    return record


def fit(
    config_path: Path,
    output: Path,
    *,
    snapshot: Path | None = None,
    bank: Path | None = None,
    steps: int | None = None,
    every_games: int | None = None,
    every_positions: int | None = None,
    replay_ratio: float | None = None,
    window_positions: int | None = None,
    max_fits: int | None = None,
    initial_checkpoint: Path | None = None,
    recovery_steps: int = 1024,
    poll_seconds: float = 5.0,
) -> dict:
    """Fit once on a snapshot or follow a bank until the total local fit count is reached.

    Manual steps are additional to the initial checkpoint and fixed for this output.
    An automatic fit at a whole-game threshold trains on the requested trailing
    window (all committed history through the trigger by default). Only newly
    consumed positions earn replay-ratio credit. Re-running resumes the same output.
    """
    if (snapshot is None) == (bank is None):
        raise ValueError("Select exactly one snapshot or bank")
    for name, value in {
        "steps": steps,
        "every_games": every_games,
        "every_positions": every_positions,
        "window_positions": window_positions,
        "max_fits": max_fits,
        "recovery_steps": recovery_steps,
    }.items():
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    if snapshot is not None:
        if steps is None or any(
            value is not None
            for value in (
                every_games,
                every_positions,
                replay_ratio,
                window_positions,
                max_fits,
            )
        ):
            raise ValueError("Manual fit takes a snapshot and exact steps")
        max_fits = 1
    elif (every_games is None) == (every_positions is None):
        raise ValueError("Bank fit requires exactly one game or position trigger")
    if replay_ratio is not None and (
        steps is not None or not math.isfinite(replay_ratio) or replay_ratio <= 0
    ):
        raise ValueError("Choose fixed steps or a positive finite replay ratio")
    if not math.isfinite(poll_seconds) or poll_seconds <= 0 or recovery_steps is None:
        raise ValueError("Polling interval and recovery interval must be positive")

    config, source, weights_only = _learner_recipe(
        Path(config_path), initial_checkpoint
    )
    training = config["training"]
    if bank is not None and steps is None and replay_ratio is None:
        replay_ratio = training["replay_ratio"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = Path(snapshot).resolve() if snapshot is not None else None
    bank = Path(bank).resolve() if bank is not None else None
    recipe = {
        "configuration": config,
        "snapshot": str(snapshot) if snapshot is not None else None,
        "snapshot_sha256": file_digest(snapshot) if snapshot is not None else None,
        "bank": str(bank) if bank is not None else None,
        "steps": steps,
        "every_games": every_games,
        "every_positions": every_positions,
        "replay_ratio": replay_ratio,
        "window_positions": window_positions,
    }
    with (output / ".learner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another learner owns {output}") from error
        source, binding = _starting_identity(
            output / "recipe.json", source, weights_only
        )
        selfplay_bank.immutable_json(output / "recipe.json", {**recipe, **binding})
        pointer = output / "published.json"
        latest = json.loads(pointer.read_text()) if pointer.exists() else {}
        if latest and file_digest(output / latest["checkpoint"]) != latest["sha256"]:
            raise ValueError("Published learner checkpoint digest differs")
        torch.set_num_threads(config["execution"]["threads_per_worker"])
        while max_fits is None or latest.get("fits", 0) < max_fits:
            start = latest.get("consumed_games", 0)
            prior_positions = latest.get("consumed_positions", 0)
            fit_index = latest.get("fits", 0) + 1
            next_shard = None
            if bank is not None:
                stop, fresh, next_shard = _wait_for_boundary(
                    bank,
                    output,
                    latest,
                    every_games,
                    every_positions,
                    poll_seconds,
                )
                snapshot = output / "snapshots" / f"{fit_index:06d}.json"
                selfplay_bank.make_snapshot(
                    bank, snapshot, stop=stop, window_positions=window_positions
                )
            replay = open_training_replay(snapshot)
            info = replay.metadata
            if latest and info["bank_id"] != latest["bank_id"]:
                raise ValueError("Bank identity changed after the prior fit")
            if bank is None:
                stop, fresh = info["games"], info["positions"]
            fit_steps = (
                steps
                if steps is not None
                else _budget(
                    prior_positions, fresh, replay_ratio, training["batch_size"]
                )
            )
            job = {
                "fit_index": fit_index,
                "steps": fit_steps,
                "fresh_positions": fresh,
                "fresh_games": stop - start,
                "next_shard": next_shard,
                "consumed_games": stop,
                "consumed_positions": prior_positions + fresh,
                "snapshot": str(snapshot),
                "snapshot_fingerprint": info["fingerprint"],
                "bank_id": info["bank_id"],
                "games": info["games"],
                "positions": info["positions"],
                "models": info["models"],
                "parent_sha256": latest.get("sha256", binding["initial_sha256"]),
            }
            latest = _run_fit(
                output,
                config,
                job,
                replay,
                output / latest["checkpoint"] if latest else source,
                binding["weights_only"] and not latest,
                recovery_steps,
            )
        _atomic_json(output / "progress.json", latest)
        return latest
