"""Status: experimental
Purpose: Audit CP15 inputs and measure the actual search512 continuation backend.
Promote when: Native continuation checks become a maintained backend contract.
"""

import dataclasses
import json
import multiprocessing
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import typer
from skyjo.engine import game as sj
from skyjo.experiments.contestants import ContestantConfig, load_model
from skyjo.experiments.experiment_config import load_configuration
from skyjo.learning.batches import states_to_batch
from skyjo.learning.checkpoint import decode_checkpoint
from skyjo.learning.predictor import LocalPredictor
from skyjo.search.batching import evaluate_concurrently
from skyjo.search.runner import search_steps

from poc.backend import native as native_extension
from poc.continuation_audit import digest, write
from poc.inference import Inference
from poc.search import make_batch
from poc.state import pack
from poc.training import play_games_locally

app = typer.Typer(add_completion=False)


@app.command()
def inputs(root: Path, previous_config: Path, source: Path):
    _, actual = load_configuration(root / "config.toml")
    _, previous = load_configuration(previous_config)
    differences = []
    for key in actual:
        if actual[key] != previous[key]:
            if key not in ("name", "description", "notes", "budget"):
                raise RuntimeError(f"Training recipe changed: {key}")
            differences.append(key)
    parent = Path(actual["initial_checkpoint"])
    payload = decode_checkpoint(parent)
    run = json.loads((parent.parent.parent / "run.json").read_text())
    assert run["status"] == "completed"
    assert payload["progress"]["iteration"] == 15
    assert payload["progress"]["generated_games"] == 30720
    assert payload["progress"]["optimizer_steps"] == 387563
    assert payload["continuation_state"]["next_game_index"] == 30720
    assert actual["budget"] == dict(
        previous["budget"], iterations=0, max_seconds=72000.0
    )
    model = load_model(parent)
    assert sum(p.numel() for p in model.parameters()) == 99484
    replay = Path(actual["replay"]["initial_dataset"])
    manifest = json.loads((replay / "manifest.json").read_text())
    assert manifest["dataset_id"] == actual["replay"]["dataset_id"]
    arrays = {
        str(p.relative_to(replay)): digest(p) for p in sorted(replay.rglob("*.npy"))
    }
    size = sum(p.stat().st_size for p in replay.rglob("*") if p.is_file())
    free = shutil.disk_usage(root).free
    assert free > 2 * size + 3 * 1024**3, (free, size)
    assert torch.backends.mps.is_available()
    assert torch.ones(1, device="mps").cpu().item() == 1
    native = Inference(model, backend="native")
    cfg = ContestantConfig.from_search_settings(actual["search"])
    make_batch(1, cfg.search, cfg.iterations)
    assert cfg.iterations == 512 and cfg.temperature == 0.25
    assert cfg.search.dirichlet_epsilon == 0.25
    assert not subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=source, text=True
    ).strip()
    write(root / "resolved-config-preflight.json", actual)
    report = {
        "passed": True,
        "config_sha256": digest(root / "config.toml"),
        "parent_checkpoint_sha256": digest(parent),
        "parent_progress": payload["progress"],
        "continuation_state": payload["continuation_state"],
        "parameters": 99484,
        "changed_config_fields": differences,
        "mps_smoke_passed": True,
        "replay_bytes": size,
        "replay_array_sha256": arrays,
        "free_bytes": free,
        "headroom_after_two_additional_replays": free - 2 * size,
        "frozen_source": str(source),
        "frozen_source_sha256": {
            str(p): digest(p) for p in sorted((source / "src").rglob("*.py"))
        },
        "native_extension_sha256": digest(native_extension.__file__),
        "native_model_load_seconds": native.prepare_seconds,
    }
    write(root / "preflight.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "passed",
                    "parameters",
                    "free_bytes",
                    "headroom_after_two_additional_replays",
                )
            }
        )
    )


def native_roots(states, inference, config, iterations, seed, concurrency=16):
    batch = make_batch(min(concurrency, len(states)), config, iterations)
    slots, next_index = {}, 0
    results = [None] * len(states)

    def fill(slot):
        nonlocal next_index
        if next_index == len(states):
            slots.pop(slot, None)
            batch.remove(slot)
            return
        index = next_index
        next_index += 1
        slots[slot] = index
        batch.set(slot, pack(states[index]), np.random.default_rng(seed + index))

    for slot in range(min(concurrency, len(states))):
        fill(slot)
    while slots:
        data = batch.advance()
        if len(data[0]):
            batch.submit(*inference(*data))
        for slot in batch.done():
            results[slots[slot]] = batch.result(slot)
            fill(slot)
    return results


def corpus(replay, count, seed):
    spatial = np.load(replay / "spatial_inputs.npy", mmap_mode="r")
    nonspatial = np.load(replay / "non_spatial_inputs.npy", mmap_mode="r")
    indices = np.random.default_rng(seed).choice(len(spatial), count, replace=False)
    states = []
    for index in indices:
        ns = nonspatial[index]
        table = np.zeros((8, 3, 4, 17), np.int16)
        table[:2] = spatial[index]
        states.append(
            sj.Skyjo(
                ns[:50].astype(np.int16),
                table,
                ns[50:65].astype(np.int16),
                2,
                int(ns[65]),
                countdown=None if ns[66] < 0 else int(ns[66]),
            )
        )
    return states


@app.command()
def search_audit(root: Path, historical: Path, count: int = 96):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, resolved = load_configuration(root / "config.toml")
    cfg = ContestantConfig.from_search_settings(resolved["search"])
    states = corpus(Path(resolved["replay"]["initial_dataset"]), 2048, 2026112205)
    batch = states_to_batch(states)
    arrays = batch.spatial_inputs, batch.non_spatial_inputs, batch.action_masks
    records = []
    for name, path in (
        ("cp15", Path(resolved["initial_checkpoint"])),
        ("old29", historical),
    ):
        model = load_model(path)
        eager, fast = Inference(model), Inference(model, backend="native")
        max_error = [0.0, 0.0]
        for start in range(0, len(states), 16):
            chunk = tuple(a[start : start + 16] for a in arrays)
            for i, (a, b) in enumerate(zip(eager(*chunk), fast(*chunk), strict=True)):
                max_error[i] = max(max_error[i], float(np.max(np.abs(a - b))))
                np.testing.assert_allclose(a, b, atol=3e-6, rtol=3e-5)
        reference = LocalPredictor(model, 512, fixed_eval_mode=True)
        for noise in (0.25, 0.0) if name == "cp15" else (0.0,):
            config = dataclasses.replace(cfg.search, dirichlet_epsilon=noise)
            policies, timings = {}, {}
            variants = (
                ("reference", "native-eager", "native-all")
                if noise
                else ("native-all", "reference", "native-eager")
            )
            for variant in variants:
                started, cpu = time.perf_counter(), time.process_time()
                if variant == "reference":
                    results = evaluate_concurrently(
                        (
                            search_steps(
                                state,
                                reference,
                                512,
                                config=config,
                                temperature=cfg.temperature,
                                rng=np.random.default_rng(2026112206 + i),
                            )
                            for i, state in enumerate(states[:count])
                        ),
                        16,
                    )
                    policies[variant] = np.stack([r.training_policy for r in results])
                else:
                    results = native_roots(
                        states[:count],
                        fast if variant == "native-all" else eager,
                        config,
                        512,
                        2026112206,
                    )
                    policies[variant] = np.stack([r["target"] for r in results])
                timings[variant] = {
                    "wall_seconds": time.perf_counter() - started,
                    "cpu_seconds": time.process_time() - cpu,
                }
            comparisons = {}
            for variant in ("native-eager", "native-all"):
                tv = np.abs(policies["reference"] - policies[variant]).sum(1) / 2
                comparisons[variant] = {
                    "exact_policies": int(np.sum(tv == 0)),
                    "greedy_matches": int(
                        np.sum(
                            policies["reference"].argmax(1)
                            == policies[variant].argmax(1)
                        )
                    ),
                    "mean_tv": float(tv.mean()),
                    "max_tv": float(tv.max()),
                }
            record = {
                "model": name,
                "checkpoint_sha256": digest(path),
                "roots": count,
                "iterations": 512,
                "noise": noise,
                "inference_rows": len(states),
                "max_value_error": max_error[0],
                "max_policy_error": max_error[1],
                "comparisons": comparisons,
                "timings": timings,
            }
            records.append(record)
            write(root / "search-audit.json", records)
            print(json.dumps(record), flush=True)


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def timed_worker(kwargs):
    start = time.perf_counter()
    games = play_games_locally(**kwargs)
    return {
        "games": len(games),
        "positions": sum(len(r.history) - 1 for g in games for r in g.result.rounds),
        "seconds": time.perf_counter() - start,
        "first_game_index": kwargs["first_game_index"],
    }


@app.command()
def generation_timing(root: Path, workers: int = 8, games: int = 128):
    _, resolved = load_configuration(root / "config.toml")
    payload = decode_checkpoint(Path(resolved["initial_checkpoint"]))
    cfg = ContestantConfig.from_search_settings(resolved["search"])
    tasks = []
    for index in range(0, games, 16):
        tasks.append(
            {
                "model_state_dict": payload["model_state_dict"],
                "model_settings": resolved["model"],
                "model_player_config": cfg,
                "players": 2,
                "number_of_games": min(16, games - index),
                "run_seed": resolved["seed"],
                "first_game_index": 30720 + index,
                "auxiliary_objectives": resolved["auxiliary_objectives"],
                "concurrent_games": 16,
            }
        )
    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=worker_init,
    ) as pool:
        results = list(pool.map(timed_worker, tasks))
    seconds = time.perf_counter() - started
    positions = sum(r["positions"] for r in results)
    report = {
        "workers": workers,
        "games": games,
        "positions": positions,
        "seconds": seconds,
        "positions_per_second": positions / seconds,
        "games_per_second": games / seconds,
        "projected_generation_seconds": 2048 / games * seconds,
        "excludes": "replay target conversion, persistence, training and cheap validation",
        "tasks": results,
    }
    write(root / f"generation-timing-{workers}.json", report)
    print(json.dumps(report), flush=True)


@app.command()
def faceoff_audit(root: Path, historical: Path):
    from poc import evaluation

    _, resolved = load_configuration(root / "config.toml")
    options = dict(
        resolved["search"],
        iterations=8,
        action_softmax_temperature=0.0,
        dirichlet_epsilon=0.0,
    )
    variant = ContestantConfig.from_search_settings(
        options, checkpoint=resolved["initial_checkpoint"]
    )
    control = ContestantConfig.from_search_settings(options, checkpoint=str(historical))
    records, timings = [], []
    for workers in (1, 4):
        result = evaluation.evaluate_checkpoints(
            evaluation.EvaluationConfig(
                control, variant, seed_count=16, seed=2026112208, workers=workers
            )
        )
        records.append(result.games)
        timings.append(result.seconds)
    assert records[0] == records[1]
    report = {
        "passed": True,
        "games_per_execution": 32,
        "workers": [1, 4],
        "identical_game_records": True,
        "search_iterations": 8,
        "production_iterations": 512,
        "seconds": timings,
        "checkpoints": result.checkpoints,
    }
    write(root / "faceoff-audit.json", report)
    print(json.dumps(report), flush=True)


@app.command()
def faceoff_timing(root: Path, historical: Path):
    from poc import evaluation, evaluation_reference

    _, resolved = load_configuration(root / "config.toml")
    options = dict(
        resolved["search"], action_softmax_temperature=0.0, dirichlet_epsilon=0.0
    )
    variant = ContestantConfig.from_search_settings(
        options, checkpoint=resolved["initial_checkpoint"]
    )
    control = ContestantConfig.from_search_settings(options, checkpoint=str(historical))
    settings = evaluation.EvaluationConfig(
        control, variant, seed_count=64, seed=2026112211, workers=8
    )
    output = root / "backend-check-cp15-old29"
    output.mkdir()
    write(
        output / "protocol.json",
        {
            "settings": dataclasses.asdict(settings),
            "backend": "native-all",
            "purpose": "Prelaunch timing and baseline calibration; no outcome acceptance threshold.",
        },
    )
    with (output / "games.jsonl").open("x", buffering=1) as stream:

        def record(game):
            stream.write(json.dumps(game) + "\n")

        result = evaluation.evaluate_checkpoints(settings, on_game=record)
    report = result.to_dict()
    report["paired"] = evaluation_reference.paired_summary(
        result.games, seed=settings.seed
    )
    write(output / "summary.json", report)
    print(
        json.dumps(
            {
                "games": len(result.games),
                "seconds": result.seconds,
                "games_per_second": len(result.games) / result.seconds,
                "paired": report["paired"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    app()
