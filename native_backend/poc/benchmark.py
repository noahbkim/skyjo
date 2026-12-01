"""End-to-end generation measurements with reproducible seeds and work counts."""

import hashlib
import json
import platform
import resource
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from skyjo.experiments.contestants import (
    ContestantConfig,
    PreparedContestant,
    load_model,
)
from skyjo.experiments.generation import _game_steps
from skyjo.learning.batches import states_to_batch
from skyjo.learning.predictor import LocalPredictor
from skyjo.search.batching import evaluate_concurrently
from skyjo.search.configuration import SearchConfig

from .generation import generate
from .inference import Inference, ReferenceInference


def config():
    return SearchConfig(
        dirichlet_epsilon=0.25,
        c_puct=1.0,
        fpu_reduction=0.0,
        target_strategy="visits",
        group_root_noise=False,
    )


def replay(games):
    """Materialize observations and observed full-game winner / search targets."""
    from skyjo.learning.targets import build_training_batch

    batches = []
    ids = []
    actions = []
    for game in games:
        b = build_training_batch(
            game.result,
            auxiliary_objectives={
                "round_score": 1.0,
                "round_raw_score": 1.0,
                "round_doubled": 1.0,
            },
        )
        batches.append(b)
        ids.extend([game.global_game_index] * len(b))
        actions.extend(
            e.action for r in game.result.rounds for e in r.history[:-1] if e.trainable
        )
    return dict(
        spatial=np.concatenate([b.spatial_inputs for b in batches]),
        nonspatial=np.concatenate([b.non_spatial_inputs for b in batches]),
        mask=np.concatenate([b.action_masks for b in batches]),
        **{
            name: np.concatenate([b.targets[name] for b in batches])
            for name in batches[0].targets
        },
        game_id=np.array(ids, np.int64),
        action=np.array(actions, np.int16),
    )


def digest(arrays):
    h = hashlib.sha256()
    for k, v in sorted(arrays.items()):
        h.update(k.encode())
        h.update(v.tobytes())
    return h.hexdigest()


def run_once(
    model, *, variant, games, concurrency, iterations, seed, first_index=0, save=None
):
    if variant not in (
        "reference",
        "reference-traced",
        "native",
        "native-traced",
        "native-all",
    ):
        raise ValueError(f"Unknown backend: {variant}")
    if min(games, concurrency, iterations) < 1:
        raise ValueError("games, concurrency and iterations must be positive")
    c = config()
    if variant.startswith("native"):
        inference = Inference(
            model,
            backend={
                "native": "torch",
                "native-traced": "traced",
                "native-all": "native",
            }[variant],
        )
        predictor = None
    elif variant == "reference":
        predictor = LocalPredictor(model, 512, fixed_eval_mode=True)
        inference = None
    elif variant == "reference-traced":
        predictor = ReferenceInference(model, True)
        inference = predictor.inference
    else:
        raise ValueError(variant)
    # Warm inference/dispatch outside timing; compilation/startup reported separately.
    from skyjo.engine import game as sj

    state = sj.start_round(
        sj.new(players=2, rng=np.random.default_rng(1)), rng=np.random.default_rng(2)
    )
    warm = states_to_batch([state] * concurrency)
    for _ in range(3):
        if inference:
            inference(warm.spatial_inputs, warm.non_spatial_inputs, warm.action_masks)
        else:
            predictor.evaluate([state] * concurrency)
    if inference:
        inference.seconds = 0.0
        inference.calls = 0
        inference.positions = 0
    start = time.perf_counter()
    cpu = time.process_time()
    if variant.startswith("native"):
        results, details = generate(
            inference,
            games=games,
            concurrency=concurrency,
            iterations=iterations,
            config=c,
            seed=seed,
            first_index=first_index,
        )
    else:
        prepared = PreparedContestant(
            ContestantConfig(iterations=iterations, temperature=0.25, search=c),
            predictor,
        )
        results = evaluate_concurrently(
            (
                _game_steps(prepared, 2, seed, i, None, 0, 1.0)
                for i in range(first_index, first_index + games)
            ),
            concurrency,
        )
        details = {}
    generation_seconds = time.perf_counter() - start
    arrays = replay(results)
    replay_seconds = time.perf_counter() - start - generation_seconds
    write_seconds = 0.0
    if save:
        write_start = time.perf_counter()
        np.savez(save, **arrays)
        write_seconds = time.perf_counter() - write_start
    elapsed = time.perf_counter() - start
    positions = len(arrays["value"])
    report = dict(
        variant=variant,
        games=games,
        concurrency=concurrency,
        iterations=iterations,
        seed=seed,
        first_index=first_index,
        wall_seconds=elapsed,
        cpu_seconds=time.process_time() - cpu,
        generation_seconds=generation_seconds,
        replay_seconds=replay_seconds,
        write_seconds=write_seconds,
        positions=positions,
        games_per_second=games / elapsed,
        positions_per_second=positions / elapsed,
        traversals_per_second=positions * iterations / generation_seconds,
        parameters=sum(p.numel() for p in model.parameters()),
        replay_sha256=digest(arrays),
        final_scores=[g.result.final_scores for g in results],
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
        config=asdict(c),
        **details,
    )
    if inference:
        report.update(
            inference_backend=inference.backend.value,
            inference_verification=inference.verification,
            inference_seconds=inference.seconds,
            evaluation_batches=inference.calls,
            evaluated_states=inference.positions,
            mean_batch_size=inference.positions / inference.calls,
            prepare_seconds=inference.prepare_seconds,
        )
    return report


def benchmark(
    *,
    checkpoint,
    output,
    variant="native-traced",
    games=8,
    concurrency=8,
    iterations=128,
    seed=20261122,
    repeats=1,
    save_replay=False,
):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_model(Path(checkpoint))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    variants = variant.split(",")
    for repeat in range(repeats):
        for name in variants if repeat % 2 == 0 else variants[::-1]:
            record = run_once(
                model,
                variant=name,
                games=games,
                concurrency=concurrency,
                iterations=iterations,
                seed=seed + repeat,
                save=output.with_suffix(f".{repeat}.{name}.npz")
                if save_replay
                else None,
            )
            record["repeat"] = repeat
            records.append(record)
            output.write_text(
                json.dumps(
                    {
                        "environment": {
                            "python": platform.python_version(),
                            "torch": torch.__version__,
                            "numpy": np.__version__,
                            "platform": platform.platform(),
                            "threads": 1,
                        },
                        "checkpoint": str(checkpoint),
                        "checkpoint_sha256": hashlib.sha256(
                            Path(checkpoint).read_bytes()
                        ).hexdigest(),
                        "records": records,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(json.dumps(record), flush=True)
    return records
