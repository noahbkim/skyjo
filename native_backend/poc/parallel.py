"""Process-local actors and inference, returning shard manifests rather than histories."""

import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_model = None


def initialize(checkpoint):
    global _model
    import torch

    from skyjo.experiments.contestants import load_model

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _model = load_model(Path(checkpoint))


def worker(task):
    from .benchmark import run_once

    start, games, kwargs, output = task
    report = run_once(
        _model,
        variant="native-all",
        games=games,
        first_index=start,
        save=output,
        **kwargs,
    )
    report["shard"] = str(output)
    return report


def run(
    *, checkpoint, output, workers, games, games_per_task, concurrency, iterations, seed
):
    if min(workers, games, games_per_task, concurrency, iterations) < 1:
        raise ValueError("all counts must be positive")
    for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    kwargs = {"concurrency": concurrency, "iterations": iterations, "seed": seed}
    tasks = [
        (i, min(games_per_task, games - i), kwargs, output / f"shard-{i:06d}.npz")
        for i in range(0, games, games_per_task)
    ]
    if any(t[-1].exists() for t in tasks):
        raise FileExistsError(
            "Use a fresh output directory; existing replay shards are preserved"
        )
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(str(Path(checkpoint).resolve()),),
    ) as pool:
        records = list(pool.map(worker, tasks))
    wall = time.perf_counter() - start
    positions = sum(r["positions"] for r in records)
    report = {
        "workers": workers,
        "games": games,
        "games_per_task": games_per_task,
        "concurrency": concurrency,
        "iterations": iterations,
        "wall_seconds_including_startup": wall,
        "positions": positions,
        "positions_per_second": positions / wall,
        "games_per_second": games / wall,
        "task_cpu_seconds": sum(r["cpu_seconds"] for r in records),
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "records": records,
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
