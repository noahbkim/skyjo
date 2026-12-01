"""Native full-search evaluation using the existing swapped-seat protocol."""

import dataclasses
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from skyjo.experiments import evaluation
from skyjo.experiments.contestants import load_model
from skyjo.learning import checkpoint
from skyjo.simulation.jobs import derive_game_seed

from .continuation_audit import digest
from .inference import Inference, InferenceBackend
from .matches import play_jobs

_inferences = None
_settings = None


def summarize_round_behavior(games):
    """Round-weighted rates; doubling counts include zero/negative raw scores."""
    records = [g["round_behavior"] for g in games]
    rounds = sum(r["rounds"] for r in records)
    no_progress = sum(r["no_progress_rounds"] for r in records)
    unknown = sum(r["unknown_ending_rounds"] for r in records)
    doubled = {
        name: sum(r["doubled_rounds"][name] for r in records)
        for name in ("control", "variant")
    }
    return {
        "rounds": rounds,
        "no_progress_rounds": no_progress,
        "unknown_ending_rounds": unknown,
        "no_progress_rate": no_progress / (rounds - unknown)
        if rounds > unknown
        else None,
        "doubled_rounds": doubled,
        "doubling_rate": {
            name: count / rounds if rounds else 0.0 for name, count in doubled.items()
        },
    }


class NativeMatchResult(evaluation.MatchResult):
    def to_dict(self):
        return {
            **super().to_dict(),
            "round_behavior": summarize_round_behavior(self.games),
            "games_per_second": len(self.games) / self.seconds
            if self.seconds > 0
            else 0.0,
        }


def initialize(settings, inference_backend="native"):
    global _inferences, _settings
    torch.set_num_threads(settings.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _settings = settings
    _inferences = {
        role: Inference(load_model(Path(config.checkpoint)), backend=inference_backend)
        for role, config in (
            ("control", settings.control),
            ("variant", settings.variant),
        )
    }


def worker(jobs):
    return play_jobs(
        _inferences,
        jobs,
        config=_settings.control.search,
        iterations=_settings.control.iterations,
        temperature=_settings.control.temperature,
        concurrency=16,
    )


def evaluate_checkpoints(
    settings: evaluation.EvaluationConfig, *, on_game=None, inference_backend="native"
):
    inference_backend = InferenceBackend(inference_backend).value
    configs = (settings.control, settings.variant)
    dictionaries = [dataclasses.asdict(c) for c in configs]
    for d in dictionaries:
        d.pop("checkpoint")
    if dictionaries[0] != dictionaries[1] or settings.first_round:
        raise ValueError(
            "Native comparison requires common search settings and full games"
        )
    if any(c.mode != "search" or c.boundary_checkpoint is not None for c in configs):
        raise ValueError("Native comparison requires standard search contestants")
    identities = {
        name: {
            "path": str(Path(config.checkpoint).resolve()),
            "sha256": digest(config.checkpoint),
        }
        for name, config in (
            ("control", settings.control),
            ("variant", settings.variant),
        )
    }
    jobs = [
        (index, derive_game_seed(settings.seed, index, 0x4556414C), seats)
        for index in range(settings.seed_count)
        for seats in (("control", "variant"), ("variant", "control"))
    ]
    tasks = [jobs[i : i + 16] for i in range(0, len(jobs), 16)]
    effective_workers = min(settings.workers, len(tasks))
    started = time.perf_counter()
    state = checkpoint.capture_rng_state()
    previous_threads = torch.get_num_threads()
    records = []
    try:

        def collect(completed):
            for game in completed:
                game.update(
                    checkpoints=identities,
                    boundary_value_checkpoints={"control": None, "variant": None},
                    inference_backend=inference_backend,
                )
                records.append(game)
                if on_game is not None:
                    on_game(game)

        if settings.workers == 1:
            initialize(settings, inference_backend)
            for task in tasks:
                collect(worker(task))
        else:
            with ProcessPoolExecutor(
                max_workers=effective_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize,
                initargs=(settings, inference_backend),
            ) as pool:
                for completed in pool.map(worker, tasks):
                    collect(completed)
        for info in identities.values():
            if digest(info["path"]) != info["sha256"]:
                raise RuntimeError("Evaluation checkpoint changed")
        records.sort(key=lambda r: (r["seed_index"], r["seats"][0] != "control"))
        return NativeMatchResult(
            settings,
            identities,
            {"control": None, "variant": None},
            tuple(records),
            time.perf_counter() - started,
            effective_workers,
        )
    finally:
        torch.set_num_threads(previous_threads)
        checkpoint.restore_rng_state(state)
