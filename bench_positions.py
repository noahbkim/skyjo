"""Status: experimental. Purpose: Compare equal fixed-root search work.
Promote when: a stable backend benchmark suite is needed.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "reference/src"))
import numpy as np
import torch
import typer
from skyjo.engine import game as sj
from skyjo.experiments.contestants import load_model
from skyjo.learning.predictor import LocalPredictor
from skyjo.search.batching import evaluate_concurrently
from skyjo.search.runner import search_steps

from poc.benchmark import config
from poc.inference import Inference
from poc.search import make_batch
from poc.state import pack


def native_searches(states, inference, budget, batch_size, seed):
    batch = make_batch(batch_size, config(), budget)
    active = {}
    results = [None] * len(states)
    next_index = 0

    def fill(slot):
        nonlocal next_index
        if next_index == len(states):
            batch.remove(slot)
            active.pop(slot, None)
            return
        i = next_index
        next_index += 1
        active[slot] = i
        batch.set(slot, pack(states[i]), np.random.default_rng(seed + i))

    for slot in range(min(batch_size, len(states))):
        fill(slot)
    while active:
        inputs = batch.advance()
        if len(inputs[0]):
            batch.submit(*inference(*inputs))
        for slot in batch.done():
            results[active[slot]] = batch.result(slot)
            fill(slot)
    return results


def benchmark(
    output: Path = Path("results/positions.json"),
    count: int = 64,
    batch_size: int = 16,
    repeats: int = 2,
):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    corpus = np.load("results/main-128.0.reference.npz")
    indices = np.random.default_rng(498).choice(
        len(corpus["value"]), count, replace=False
    )
    states = []
    for i in indices:
        ns = corpus["nonspatial"][i]
        table = np.zeros((8, 3, 4, 17), np.int16)
        table[:2] = corpus["spatial"][i]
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
    records = []
    comparisons = []
    for checkpoint in ("checkpoint.pth", "rich-checkpoint.pth"):
        model = load_model(Path("inputs") / checkpoint)
        reference = LocalPredictor(model, 512, fixed_eval_mode=True)
        native = Inference(model, backend="native")
        reference.evaluate(states[:batch_size])
        for budget in (32, 128, 512):
            for repeat in range(repeats):
                results = {}
                seed = 701 + repeat * 1000
                for name in (
                    ("reference", "native-all")
                    if repeat % 2 == 0
                    else ("native-all", "reference")
                ):
                    start = time.perf_counter()
                    cpu = time.process_time()
                    if name == "reference":
                        result = evaluate_concurrently(
                            (
                                search_steps(
                                    s,
                                    reference,
                                    budget,
                                    config=config(),
                                    temperature=0.25,
                                    rng=np.random.default_rng(seed + i),
                                )
                                for i, s in enumerate(states)
                            ),
                            batch_size,
                        )
                        results[name] = [r.training_policy for r in result]
                    else:
                        result = native_searches(
                            states, native, budget, batch_size, seed
                        )
                        results[name] = [r["target"] for r in result]
                    wall = time.perf_counter() - start
                    records.append(
                        {
                            "checkpoint": checkpoint,
                            "variant": name,
                            "iterations": budget,
                            "repeat": repeat,
                            "roots": count,
                            "batch_size": batch_size,
                            "wall_seconds": wall,
                            "cpu_seconds": time.process_time() - cpu,
                            "traversals_per_second": count * budget / wall,
                        }
                    )
                    print(json.dumps(records[-1]), flush=True)
                a, b = (
                    np.asarray(results["reference"]),
                    np.asarray(results["native-all"]),
                )
                comparisons.append(
                    {
                        "checkpoint": checkpoint,
                        "iterations": budget,
                        "repeat": repeat,
                        "exact_policy_fraction": float(np.mean(np.all(a == b, axis=1))),
                        "mean_total_variation": float(
                            np.abs(a - b).sum(axis=1).mean() / 2
                        ),
                        "max_total_variation": float(
                            np.abs(a - b).sum(axis=1).max() / 2
                        ),
                        "greedy_action_agreement": float(
                            np.mean(a.argmax(1) == b.argmax(1))
                        ),
                    }
                )
                output.write_text(
                    json.dumps(
                        {
                            "position_indices": indices.tolist(),
                            "records": records,
                            "comparisons": comparisons,
                        },
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    typer.run(benchmark)
