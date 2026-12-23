"""Native full-search evaluation using the existing swapped-seat protocol."""

import dataclasses
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from skyjo.experiments import evaluation, faceoff_replay
from skyjo.experiments.contestants import load_model
from skyjo.experiments.runs import file_digest
from skyjo.learning import checkpoint
from skyjo.simulation.jobs import derive_game_seed

from .inference import Inference, InferenceBackend
from .matches import play_jobs

_inferences = None
_settings = None
_capture_dir = None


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
        decisions = sum(sum(game["decisions"].values()) for game in self.games)
        return {
            **super().to_dict(),
            "round_behavior": summarize_round_behavior(self.games),
            "decisions": decisions,
            "amortized_wall_seconds_per_decision": self.seconds / decisions
            if decisions
            else None,
            "games_per_second": len(self.games) / self.seconds
            if self.seconds > 0
            else 0.0,
        }


def initialize(settings, inference_backend="native", capture_dir=None):
    global _inferences, _settings, _capture_dir
    torch.set_num_threads(settings.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _settings = settings
    _capture_dir = capture_dir
    _inferences = {
        role: Inference(
            load_model(Path(config.checkpoint)),
            backend=inference_backend,
            boundary_checkpoint=config.boundary_checkpoint,
        )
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
        capture_dir=_capture_dir,
        settlement_samples_per_visit_by_role={
            "control": _settings.control.search.settlement_samples_per_visit,
            "variant": _settings.variant.search.settlement_samples_per_visit,
        },
    )


def evaluate_checkpoints(
    settings: evaluation.EvaluationConfig,
    *,
    on_game=None,
    inference_backend="native",
    capture_dir=None,
):
    inference_backend = InferenceBackend(inference_backend).value
    configs = (settings.control, settings.variant)
    dictionaries = [dataclasses.asdict(c) for c in configs]
    for d in dictionaries:
        d.pop("checkpoint")
        d.pop("boundary_checkpoint")
        d["search"].pop("settlement_samples_per_visit")
    if dictionaries[0] != dictionaries[1] or settings.first_round:
        raise ValueError(
            "Native comparison requires common search settings and full games"
        )
    if any(c.mode != "search" for c in configs):
        raise ValueError("Native comparison requires standard search contestants")
    identities = {
        name: {
            "path": str(Path(config.checkpoint).resolve()),
            "sha256": file_digest(Path(config.checkpoint)),
        }
        for name, config in (
            ("control", settings.control),
            ("variant", settings.variant),
        )
    }
    boundary_identities = {}
    for role, board in identities.items():
        override = getattr(settings, role).boundary_checkpoint
        if override is not None:
            path = Path(override).resolve()
            boundary_identities[role] = {"path": str(path), "sha256": file_digest(path)}
        elif "boundary_value" in checkpoint.decode_checkpoint(board["path"]):
            boundary_identities[role] = {**board, "source": "bundled"}
        else:
            boundary_identities[role] = None
    if capture_dir is not None:
        capture_dir = Path(capture_dir).resolve()
        evaluation.initialize_capture(
            capture_dir,
            settings,
            identities,
            boundary_identities,
            backend=f"native-search/{inference_backend}-inference",
        )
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
                    boundary_value_checkpoints=boundary_identities,
                    inference_backend=inference_backend,
                )
                records.append(game)
                if on_game is not None:
                    on_game(game)

        if settings.workers == 1:
            initialize(settings, inference_backend, capture_dir)
            for task in tasks:
                collect(worker(task))
        else:
            with ProcessPoolExecutor(
                max_workers=effective_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initialize,
                initargs=(settings, inference_backend, capture_dir),
            ) as pool:
                for completed in pool.map(worker, tasks):
                    collect(completed)
        for info in (*identities.values(), *boundary_identities.values()):
            if info is not None and file_digest(Path(info["path"])) != info["sha256"]:
                raise RuntimeError("Evaluation checkpoint changed")
        snapshot = (
            faceoff_replay.finalize(capture_dir) if capture_dir is not None else None
        )
        records.sort(key=lambda r: (r["seed_index"], r["seats"][0] != "control"))
        return NativeMatchResult(
            settings,
            identities,
            boundary_identities,
            tuple(records),
            time.perf_counter() - started,
            effective_workers,
            training_snapshot=str(snapshot) if snapshot is not None else None,
        )
    finally:
        torch.set_num_threads(previous_threads)
        checkpoint.restore_rng_state(state)
