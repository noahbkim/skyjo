"""Seat-balanced full-game or first-round comparisons, independent of training."""

from __future__ import annotations

import dataclasses
import logging
import multiprocessing as mp
import pathlib
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import torch

from skyjo.analytics.comparisons import summarize_match, summarize_paired_games
from skyjo.engine import game as sj
from skyjo.experiments import contestants, faceoff_replay, runs
from skyjo.experiments.activity import faceoff_message
from skyjo.experiments.contestants import ContestantConfig
from skyjo.learning import checkpoint
from skyjo.simulation import play
from skyjo.simulation.jobs import GameRandomStreams, derive_game_seed

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class EvaluationConfig:
    control: ContestantConfig
    variant: ContestantConfig
    seed_count: int = 32
    seed: int = 0
    workers: int = 1
    threads: int = 1
    first_round: bool = False

    def __post_init__(self):
        for name in ("seed_count", "workers", "threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"evaluation.{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("evaluation.seed must fit a uint32")
        if self.control.checkpoint is None or self.variant.checkpoint is None:
            raise ValueError("Checkpoint comparisons require two checkpoint paths")


@dataclasses.dataclass(frozen=True)
class MatchResult:
    settings: EvaluationConfig
    checkpoints: dict
    boundary_checkpoints: dict
    games: tuple[dict, ...]
    seconds: float
    effective_workers: int
    training_snapshot: str | None = None

    def to_dict(self):
        return {
            "settings": dataclasses.asdict(self.settings),
            "execution": {
                "requested_workers": self.settings.workers,
                "effective_workers": self.effective_workers,
                "threads_per_worker": self.settings.threads,
            },
            "checkpoints": self.checkpoints,
            "boundary_value_checkpoints": self.boundary_checkpoints,
            "games": list(self.games),
            **summarize_match(self.games),
            "evaluation_seconds": self.seconds,
            **(
                {"training_snapshot": self.training_snapshot}
                if self.training_snapshot
                else {}
            ),
        }


def supports_training_capture(settings: EvaluationConfig) -> bool:
    """Each search seat supplies visit targets when the full outcome is observed."""
    return not settings.first_round and "search" in (
        settings.control.mode,
        settings.variant.mode,
    )


def initialize_capture(directory, settings, checkpoints, boundary_checkpoints, backend):
    if not supports_training_capture(settings):
        raise ValueError("Training capture requires a full game with a search player")
    faceoff_replay.initialize(
        directory,
        checkpoints=checkpoints,
        settings={
            **dataclasses.asdict(settings),
            "backend": backend,
            "boundary_checkpoints": boundary_checkpoints,
            "training_policy": "root_visits",
        },
        expected_games=2 * settings.seed_count,
    )


def _build_agents(configurations):
    agents = {
        name: contestants.prepare(config) for name, config in configurations.items()
    }
    if any(agent.evaluator.model.players != 2 for agent in agents.values()):
        raise ValueError("Checkpoint evaluation currently requires two players")
    return agents


def _play_game(agents, job, *, first_round=False, capture_dir=None):
    index, seed, seats = job
    streams = GameRandomStreams.from_seed(seed)
    player_seeds = streams.search.integers(0, 2**32, size=2)
    players = [
        agents[name].player(np.random.default_rng(int(player_seeds[i])))
        for i, name in enumerate(seats)
    ]
    if first_round:
        history = play.play_round(
            players, environment_rng=streams.environment, action_rng=streams.actions
        )
        scores = tuple(
            map(int, sj.get_fixed_perspective_round_scores(history[-1].state))
        )
        winners = tuple(i for i, score in enumerate(scores) if score == min(scores))
    else:
        result = play.play_game(
            players, environment_rng=streams.environment, action_rng=streams.actions
        )
        scores, winners = result.final_scores, result.winners
        if capture_dir is not None:
            # A policy-only opponent contributes moves to the observed history,
            # but has no search visits to supply a training target.
            for rd in result.rounds:
                for i, entry in enumerate(rd.history[:-1]):
                    role = seats[sj.get_player(entry.state)]
                    if agents[role].config.mode == "policy":
                        rd.history[i] = entry._replace(trainable=False)
            game_id = index * 2 + seats.index("control")
            faceoff_replay.write_games(capture_dir, [(game_id, seed, seats, result)])
    variant_seat = seats.index("variant")
    return {
        "seed": seed,
        "seed_index": index,
        "seats": list(seats),
        "cumulative_scores": list(scores),
        "round_behavior": {"rounds": 1 if first_round else len(result.rounds)},
        **({"round_scores": list(scores)} if first_round else {}),
        "variant_win_credit": (1.0 / len(winners) if variant_seat in winners else 0.0),
        "control_minus_variant": scores[1 - variant_seat] - scores[variant_seat],
    }


_worker_agents = None
_worker_inputs = None
_worker_first_round = False
_worker_capture_dir = None


def _initialize_worker(configurations, threads, first_round, capture_dir):
    global _worker_agents, _worker_inputs, _worker_first_round, _worker_capture_dir
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _worker_agents = None
    _worker_inputs = configurations
    _worker_first_round = first_round
    _worker_capture_dir = capture_dir


def _play_worker_game(job):
    global _worker_agents
    if _worker_agents is None:
        # Load once per worker and report loading errors through the task future.
        _worker_agents = _build_agents(_worker_inputs)
    return _play_game(
        _worker_agents,
        job,
        first_round=_worker_first_round,
        capture_dir=_worker_capture_dir,
    )


def evaluate_checkpoints(
    settings: EvaluationConfig,
    *,
    on_game: Callable[[dict], None] | None = None,
    capture_dir: pathlib.Path | None = None,
) -> MatchResult:
    """Compare both seats; frozen evaluators load once per worker."""
    rng_state = checkpoint.capture_rng_state()
    previous_threads = torch.get_num_threads()
    started = time.perf_counter()
    configurations = {"control": settings.control, "variant": settings.variant}
    try:
        torch.set_num_threads(settings.threads)
        identities = {
            name: {
                "path": str(pathlib.Path(config.checkpoint).resolve()),
                "sha256": runs.file_digest(pathlib.Path(config.checkpoint)),
            }
            for name, config in configurations.items()
        }
        boundary_identities = {
            name: None
            if config.boundary_checkpoint is None
            else {
                "path": str(pathlib.Path(config.boundary_checkpoint).resolve()),
                "sha256": runs.file_digest(pathlib.Path(config.boundary_checkpoint)),
            }
            for name, config in configurations.items()
        }
        if capture_dir is not None:
            # The target is a readout of the completed search. Leave the acting
            # temperature, action strategy and all tree decisions as configured.
            configurations = {
                name: dataclasses.replace(
                    config,
                    search=dataclasses.replace(config.search, target_strategy="visits"),
                )
                for name, config in configurations.items()
            }
        agents = _build_agents(configurations)
        for name, agent in agents.items():
            if (
                configurations[name].mode == "search"
                and boundary_identities[name] is None
                and getattr(agent.evaluator.model, "boundary_value_model", None)
                is not None
            ):
                boundary_identities[name] = {**identities[name], "source": "bundled"}
        if capture_dir is not None:
            capture_dir = pathlib.Path(capture_dir).resolve()
            initialize_capture(
                capture_dir, settings, identities, boundary_identities, "python"
            )
        jobs = []
        for index in range(settings.seed_count):
            seed = derive_game_seed(settings.seed, index, 0x4556414C)
            for seats in (("control", "variant"), ("variant", "control")):
                jobs.append((index, seed, seats))
        records = []

        def collect(record):
            record.update(
                checkpoints=identities, boundary_value_checkpoints=boundary_identities
            )
            records.append(record)
            if on_game is not None:
                on_game(record)

        effective_workers = min(settings.workers, len(jobs))
        if effective_workers == 1:
            for job in jobs:
                collect(
                    _play_game(
                        agents,
                        job,
                        first_round=settings.first_round,
                        capture_dir=capture_dir,
                    )
                )
        else:
            del agents
            executor = ProcessPoolExecutor(
                max_workers=effective_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_initialize_worker,
                initargs=(
                    configurations,
                    settings.threads,
                    settings.first_round,
                    capture_dir,
                ),
            )
            remaining = iter(jobs)
            pending = set()
            try:
                for _ in range(effective_workers):
                    pending.add(executor.submit(_play_worker_game, next(remaining)))
                while pending:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        collect(future.result())
                        job = next(remaining, None)
                        if job is not None:
                            pending.add(executor.submit(_play_worker_game, job))
            finally:
                for future in pending:
                    future.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
        records.sort(
            key=lambda record: (record["seed_index"], record["seats"][0] != "control")
        )
        snapshot = (
            faceoff_replay.finalize(capture_dir) if capture_dir is not None else None
        )
        return MatchResult(
            settings,
            identities,
            boundary_identities,
            tuple(records),
            time.perf_counter() - started,
            effective_workers,
            str(snapshot) if snapshot is not None else None,
        )
    finally:
        torch.set_num_threads(previous_threads)
        checkpoint.restore_rng_state(rng_state)


def launch_comparison(
    settings: EvaluationConfig,
    runs_dir: pathlib.Path,
    *,
    repository: pathlib.Path,
    allow_dirty=False,
    activity_path: pathlib.Path | None = None,
    capture_training: bool = True,
):
    """Record a complete comparison, preserving completed games on failure."""
    import json

    config = dataclasses.asdict(settings)
    recorder = runs.RunRecorder.create(
        root=runs_dir,
        repository=repository,
        input_path=pathlib.Path("evaluation.json"),
        input_bytes=json.dumps(config, indent=2).encode(),
        configuration=config,
        entrypoint="run_checkpoint_comparison.py:compare",
        activity_path=activity_path,
        invocation=[],
        allow_dirty=allow_dirty,
    )
    completed = 0

    def record_game(record):
        nonlocal completed
        completed += 1
        recorder.record_event(
            "evaluation_game_completed",
            progress={"evaluated_games": completed},
            context=record,
        )
        logger.info(
            "Evaluation game %s/%s: %s",
            completed,
            settings.seed_count * 2,
            record["cumulative_scores"],
        )

    with recorder:
        label = (
            f"Faceoff {settings.variant.checkpoint} vs {settings.control.checkpoint}"
        )
        recorder.activity(f"{label} started | {2 * settings.seed_count} games")
        replay_dir = (
            recorder.path / "faceoff-replay"
            if capture_training and supports_training_capture(settings)
            else None
        )
        result = evaluate_checkpoints(
            settings, on_game=record_game, capture_dir=replay_dir
        )
        report = result.to_dict()
        report.update(summarize_paired_games(result.games, seed=settings.seed))
        path = recorder.path / "comparison.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        recorder.register_artifact(
            path, kind="checkpoint_comparison", progress={"evaluated_games": completed}
        )
        if result.training_snapshot:
            recorder.register_artifact(
                pathlib.Path(result.training_snapshot),
                kind="training_snapshot",
                progress={"evaluated_games": completed},
            )
        recorder.activity(
            faceoff_message(
                label,
                completed,
                report["variant_win_fraction"],
                report["win_credit_ci95"],
                report["control_minus_variant_margin"],
            )
        )
    return recorder.path
