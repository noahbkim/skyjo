"""Verify the actual resumed state before allowing the first actor generation."""

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from skyjo.experiments.experiment_config import load_configuration
from skyjo.learning.checkpoint import decode_checkpoint


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare_receipt(config: Path, output: Path) -> Path:
    """Pin the parent and every replay array before starting a continuation."""
    receipt = output / "preflight.json"
    if receipt.exists():
        raise FileExistsError(f"Audit receipt already exists: {receipt}")
    _, settings = load_configuration(config)
    if not settings["initial_checkpoint"]:
        raise ValueError("Native continuation auditing requires an initial_checkpoint")
    replay = Path(settings["replay"]["initial_dataset"])
    files = sorted(p for p in replay.rglob("*") if p.is_file())
    array_hashes = {
        p.relative_to(replay).as_posix(): digest(p) for p in files if p.suffix == ".npy"
    }
    if not array_hashes:
        raise ValueError(f"No saved replay arrays in {replay}")
    payload = {
        "parent_checkpoint_sha256": digest(settings["initial_checkpoint"]),
        "replay_bytes": sum(p.stat().st_size for p in files),
        "replay_array_sha256": array_hashes,
    }
    output.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output) as temporary:
        json.dump(payload, temporary, indent=2)
        temporary.write("\n")
        temporary.flush()
        # Publish a complete receipt, even when two callers prepare it concurrently.
        os.link(temporary.name, receipt)
    return receipt


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b))
        )
    return a == b


def verify_restore(parent, initial, source_replay, child_replay, expected_hashes):
    checks = {
        key: same(parent[key], initial[key])
        for key in (
            "model_state_dict",
            "progress",
            "sampling_rng_state",
            "rng_state",
            "continuation_state",
            "scheduler_state_dict",
        )
    }
    if not all(checks.values()):
        raise RuntimeError(f"Continuation state mismatch: {checks}")
    old, new = parent["optimizer_state_dict"], initial["optimizer_state_dict"]
    if not same(old["state"], new["state"]):
        raise RuntimeError("Adam moments changed during restoration")
    changes = []
    for a, b in zip(old["param_groups"], new["param_groups"], strict=True):
        if a.keys() != b.keys():
            raise RuntimeError("Adam parameter group keys changed")
        for key in a:
            if not same(a[key], b[key]):
                if key != "lr" or a[key] != 0.0001 or b[key] != 0.001:
                    raise RuntimeError(f"Unexpected optimizer setting change: {key}")
                changes.append({"key": key, "parent": a[key], "child": b[key]})
    checks["optimizer_moments"] = True
    for name, expected in expected_hashes.items():
        if (
            digest(source_replay / name) != expected
            or digest(child_replay / name) != expected
        ):
            raise RuntimeError(f"Replay contents changed: {name}")
    return {
        "passed": True,
        "checks": checks,
        "optimizer_group_changes": changes,
        "replay_arrays_exact": len(expected_hashes),
    }


@contextmanager
def restore_gate(config, output, *, inference_backend="native"):
    """Verify persisted initial artifacts and disk space before generation starts."""
    from skyjo.experiments.artifacts import RunArtifacts

    _, resolved = load_configuration(config)
    parent_path = Path(resolved["initial_checkpoint"])
    source_replay = Path(resolved["replay"]["initial_dataset"])
    parent = decode_checkpoint(parent_path)
    preflight = json.loads((output / "preflight.json").read_text())
    if digest(parent_path) != preflight["parent_checkpoint_sha256"]:
        raise RuntimeError("Parent checkpoint changed since preflight")
    expected = preflight["replay_array_sha256"]
    original_save = RunArtifacts.save_replay

    def checked_save(artifacts, replay, **kwargs):
        # At full capacity, one new staging snapshot plus a 3 GiB safety reserve.
        needed = preflight["replay_bytes"] + 3 * 1024**3
        if shutil.disk_usage(artifacts.replay_path.parent.parent).free < needed:
            raise RuntimeError("Insufficient free space for an atomic replay save")
        result = original_save(artifacts, replay, **kwargs)
        if kwargs["generation_iteration"] is None:
            run = artifacts.replay_path.parent.parent
            initial = decode_checkpoint(run / "checkpoints/checkpoint_000000.pth")
            report = verify_restore(
                parent, initial, source_replay, artifacts.replay_path, expected
            )
            report.update(
                run=str(run),
                parent_checkpoint=str(parent_path),
                inherited_progress=parent["progress"],
                backend=f"native search and {inference_backend} inference; frozen learner",
            )
            write(output / "restore-verification.json", report)
        return result

    RunArtifacts.save_replay = checked_save
    try:
        yield
    finally:
        RunArtifacts.save_replay = original_save
