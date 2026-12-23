"""Generate an append-only bank using independently pinned self-play tasks."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import logging
import multiprocessing
import os
import re
import shutil
import signal
import threading
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from skyjo.experiments import experiment_config, generation, runs, selfplay_bank
from skyjo.experiments.contestants import ContestantConfig, checkpoint_model_settings
from skyjo.experiments.selfplay_training import create_random_potential_clear_position
from skyjo.learning import checkpoint as checkpoints

logger = logging.getLogger(__name__)


def _freeze(bank: Path, source: Path, digest: str) -> Path:
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid checkpoint SHA-256")
    destination = bank / "actors" / f"{digest}.pth"
    if destination.exists():
        if runs.file_digest(destination) != digest:
            raise ValueError(
                f"Frozen checkpoint failed SHA-256 verification: {destination}"
            )
        return destination
    temporary = destination.with_suffix(".tmp")
    try:
        with source.open("rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())
        if runs.file_digest(temporary) != digest:
            raise ValueError(
                f"Checkpoint content differs from its declared SHA-256: {source}"
            )
        temporary.replace(destination)
        selfplay_bank.sync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _pin_input(bank: Path, source: Path, expected: str | None) -> str:
    """Use the original file when available or its verified, previously frozen copy."""
    if expected is not None and not source.exists():
        source = bank / "actors" / f"{expected}.pth"
    digest = runs.file_digest(source)
    if expected is not None and digest != expected:
        raise ValueError(
            f"Checkpoint content differs from the bank's recorded SHA-256: {source}"
        )
    _freeze(bank, source, digest)
    return digest


def _current_actor(bank: Path, follow: Path | None, previous: str) -> str:
    if follow is None:
        return previous
    try:
        publication = json.loads(follow.read_text())
    except FileNotFoundError:
        return previous
    path = Path(publication["checkpoint"])
    if path.is_absolute():
        raise ValueError("A publication must reference a relative checkpoint path")
    digest = publication["sha256"]
    if digest != previous:
        _freeze(bank, follow.parent / path, digest)
    return digest


def _produce(bank: Path, assignment: dict, config: dict) -> None:
    digest = assignment["checkpoint_sha256"]
    actor = bank / "actors" / f"{digest}.pth"
    if runs.file_digest(actor) != digest:
        raise ValueError(f"Frozen actor failed SHA-256 verification: {actor}")
    payload = checkpoints.decode_checkpoint(actor)
    saved = payload["configuration"]
    players = config["players"]
    if saved["players"] != players:
        raise ValueError("Actor and bank player counts differ")

    model, actor_heads = checkpoint_model_settings(saved)

    play = generation.play_games_locally
    if config["backend"] == "native":
        from native_backend.poc.training import play_games_locally

        play = play_games_locally
    settings = config["generation"]
    search = dict(config["search"])
    if config.get("boundary_sha256"):
        frozen = bank / "actors" / f"{config['boundary_sha256']}.pth"
        if runs.file_digest(frozen) != config["boundary_sha256"]:
            raise ValueError(
                f"Frozen boundary head failed SHA-256 verification: {frozen}"
            )
        search["boundary_value_checkpoint"] = str(frozen)
    games = play(
        model_state_dict=payload["model_state_dict"],
        boundary_payload=payload.get("boundary_value"),
        model_settings=model,
        model_player_config=ContestantConfig.from_search_settings(search),
        players=players,
        number_of_games=assignment["count"],
        run_seed=config["seed"],
        first_game_index=assignment["start"],
        start_state_generator=(
            create_random_potential_clear_position
            if settings["start_state"] == "potential_clear"
            else None
        ),
        auxiliary_objectives=actor_heads,
        fast_search_iterations=settings["fast_search_iterations"],
        full_search_probability=settings["full_search_probability"],
        concurrent_games=settings["concurrent_games"],
    )
    selfplay_bank.write_shard(
        bank,
        assignment,
        games,
        run_seed=config["seed"],
        auxiliary_objectives=config["auxiliary_objectives"],
        auxiliary_targets=config["auxiliary_targets"],
    )


@contextlib.contextmanager
def _stop_signals():
    """Let the owner drain assigned games on Ctrl-C or service shutdown."""
    stop = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, lambda *_: stop.set())
    try:
        yield stop
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _init_worker(threads):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    generation.configure_torch_worker(threads)


def _pool(workers, threads):
    return ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(threads,),
        mp_context=multiprocessing.get_context("spawn"),
    )


def _receipt(bank, assignment):
    path = bank / "shards" / f"{assignment['start']:012d}" / "manifest.json"
    try:
        receipt = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    if receipt["assignment"] != assignment:
        raise ValueError(
            f"Committed shard conflicts with assigned actor or range: {path}"
        )
    return receipt


@dataclasses.dataclass
class _Journal:
    next_game: int
    actor: str
    pending: deque
    games: int
    positions: int
    ahead: dict

    def committed(self, receipt):
        self.ahead[receipt["start"]] = receipt
        while self.games in self.ahead:
            current = self.ahead.pop(self.games)
            self.games += current["count"]
            self.positions += current["positions"]


def _recover(bank: Path, bootstrap: str) -> _Journal:
    prefix = selfplay_bank.contiguous(bank)
    games = sum(r["count"] for r in prefix)
    actor = prefix[-1]["checkpoint_sha256"] if prefix else bootstrap
    journal = _Journal(
        games, actor, deque(), games, sum(r["positions"] for r in prefix), {}
    )
    for path in sorted((bank / "assignments").glob("*.json")):
        if int(path.stem) < games:
            continue
        task = json.loads(path.read_text())
        if (
            task["start"] != journal.next_game
            or int(path.stem) != task["start"]
            or task["count"] <= 0
        ):
            raise ValueError(
                f"Gap or invalid range in generator assignment journal: {path}"
            )
        journal.next_game += task["count"]
        journal.actor = task["checkpoint_sha256"]
        receipt = _receipt(bank, task)
        if receipt is None:
            journal.pending.append(task)
        else:
            journal.committed(receipt)
    return journal


def _next_task(bank, journal, follow, goal, size):
    if journal.pending:
        return journal.pending.popleft()
    remaining = size if goal is None else min(size, goal - journal.next_game)
    if remaining <= 0:
        return None
    actor = _current_actor(bank, follow, journal.actor)
    task = {"start": journal.next_game, "count": remaining, "checkpoint_sha256": actor}
    selfplay_bank.immutable_json(
        bank / "assignments" / f"{journal.next_game:012d}.json", task
    )
    journal.next_game += remaining
    journal.actor = actor
    return task


def _fill(bank, config, follow, goal, size, journal, pool, workers, stop, status):
    active = {}
    while True:
        while not stop.is_set() and len(active) < workers:
            # Bound the amount of out-of-order work behind a stalled shard.
            if len(journal.ahead) >= workers and not journal.pending:
                break
            task = _next_task(bank, journal, follow, goal, size)
            if task is None:
                break
            active[pool.submit(_produce, bank, task, config)] = task
        if not active:
            return
        status("draining" if stop.is_set() else "generating", len(active))
        finished, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
        for future in finished:
            task = active.pop(future)
            future.result()
            receipt = _receipt(bank, task)
            if receipt is None:
                raise RuntimeError(
                    "Worker exited without committing its assigned shard"
                )
            journal.committed(receipt)


def _run(bank, config, follow, goal, workers, threads, size, stop, retries):
    journal = _recover(bank, config["bootstrap_sha256"])
    if goal is not None and journal.games < goal < journal.next_game:
        raise ValueError(
            f"Resume goal must cover previously assigned games through {journal.next_game}"
        )

    def status(state, active, **extra):
        summary = {
            "state": state,
            "games": journal.games,
            "positions": journal.positions,
            "assigned_games": journal.next_game,
            "in_flight": active,
            "goal_games": goal,
            "checkpoint_sha256": journal.actor,
            "updated_at": runs.utc_now(),
            **extra,
        }
        runs._atomic_json(bank / "generator-status.json", summary)
        return summary

    failures = 0
    retry_at = None
    try:
        while not stop.is_set() and (goal is None or journal.games < goal):
            try:
                with _pool(workers, threads) as pool:
                    _fill(
                        bank,
                        config,
                        follow,
                        goal,
                        size,
                        journal,
                        pool,
                        workers,
                        stop,
                        status,
                    )
            except (OSError, RuntimeError) as exc:
                # Shards committed before a worker or process pool failed survive.
                journal = _recover(bank, config["bootstrap_sha256"])
                if goal is not None and journal.games >= goal:
                    break
                failures = failures + 1 if retry_at == journal.games else 1
                retry_at = journal.games
                if failures > retries:
                    raise
                logger.warning("Restarting workers at game %d after %s", retry_at, exc)
        return status("stopped" if stop.is_set() else "completed", 0)
    except Exception as exc:
        journal = _recover(bank, config["bootstrap_sha256"])
        status("failed", 0, error=f"{type(exc).__name__}: {exc}")
        raise


def _actor_recipe(path: Path) -> dict:
    """Resolve inherited actor and label settings independently of the original fit."""
    supplied, _ = experiment_config.configuration_sources(path)
    actor_fields = {
        "players",
        "seed",
        "search",
        "selfplay",
        "execution",
        "auxiliary_objectives",
        "auxiliary_targets",
    }
    # Leave unknown fields for the common schema validator to catch as typos.
    ignored = (experiment_config.DEFAULTS.keys() - actor_fields) | {"derived"}
    actor = {key: value for key, value in supplied.items() if key not in ignored}
    for section, unused in (
        ("execution", {"device", "debug"}),
        ("selfplay", {"games_per_iteration"}),
    ):
        if isinstance(actor.get(section), dict):
            actor[section] = {
                k: v for k, v in actor[section].items() if k not in unused
            }
    # The generator verifies the original or restored boundary file under the bank
    # lock. Preserve its declared location in the semantic recipe across resumes.
    search = actor.get("search")
    boundary = (
        search.pop("boundary_value_checkpoint", None)
        if isinstance(search, dict)
        else None
    )
    recipe = experiment_config.resolve_configuration(actor, base_directory=path.parent)
    recipe["search"]["boundary_value_checkpoint"] = boundary
    return recipe


def generate(
    bank: Path,
    config_path: Path,
    checkpoint: Path,
    *,
    follow: Path | None = None,
    games: int | None = None,
    backend: str = "python",
    max_retries: int = 2,
) -> dict:
    """Fill a bank to a lifetime total of games, or run until signalled when omitted.

    Each assignment polls the published model and pins its digest through retries.
    Workers finish their current assignments on shutdown. Re-running a completed
    finite command is idempotent. A larger target extends the existing bank.
    """
    if games is not None and (type(games) is not int or games < 0):
        raise ValueError("games must be a nonnegative lifetime total")
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if backend not in {"python", "native"}:
        raise ValueError("backend must be python or native")
    bank = Path(bank).resolve()
    bank.mkdir(parents=True, exist_ok=True)
    follow = Path(follow).resolve() if follow is not None else None
    recipe = _actor_recipe(Path(config_path).resolve())
    with (bank / "generator.lock").open("a") as lock, _stop_signals() as stop:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another generator owns {bank}") from exc
        for directory in ("actors", "assignments"):
            (bank / directory).mkdir(exist_ok=True)
        config = {
            k: recipe[k]
            for k in (
                "players",
                "seed",
                "search",
                "auxiliary_targets",
                "auxiliary_objectives",
            )
        }
        header = bank / "bank.json"
        existing = json.loads(header.read_text())["config"] if header.exists() else {}
        if (
            existing
            and "settlement_samples_per_visit" not in existing.get("search", {})
            and config["search"].get("settlement_samples_per_visit") == 1
        ):
            config["search"].pop("settlement_samples_per_visit")
        digest = _pin_input(bank, Path(checkpoint), existing.get("bootstrap_sha256"))
        boundary = config["search"]["boundary_value_checkpoint"]
        if boundary:
            recorded = existing.get("search", {}).get("boundary_value_checkpoint")
            expected = existing.get("boundary_sha256") if boundary == recorded else None
            config["boundary_sha256"] = _pin_input(bank, Path(boundary), expected)
        config.update(
            bootstrap_sha256=digest,
            publication=str(follow) if follow else None,
            backend=backend,
            threads_per_worker=recipe["execution"]["threads_per_worker"],
            generation={
                k: v
                for k, v in recipe["selfplay"].items()
                if k != "games_per_iteration"
            },
        )
        if backend == "native":
            from skyjo.experiments.warm_start import native_backend

            config["native_source_sha256"] = native_backend()["source_sha256"]
        selfplay_bank.initialize_bank(bank, config)
        execution = recipe["execution"]
        return _run(
            bank,
            config,
            follow,
            games,
            execution["workers"],
            execution["threads_per_worker"],
            recipe["selfplay"]["games_per_task"],
            stop,
            max_retries,
        )
