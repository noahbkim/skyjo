"""CPU game-generation workers for evolving self-play model snapshots."""

from __future__ import annotations

import logging
import queue
import typing

import numpy as np
import torch

from skyjo.engine import game as sj
from skyjo.experiments import contestants, experiment_training
from skyjo.experiments.contestants import ContestantConfig
from skyjo.experiments.playout_budget import BUDGET_SEED_STREAM, RandomizedBudgetPlayer
from skyjo.learning import models
from skyjo.search.batching import evaluate_concurrently
from skyjo.simulation import play
from skyjo.simulation.jobs import GameRandomStreams, GeneratedGame, derive_game_seed

logger = logging.getLogger(__name__)

StartStateGenerator = typing.Callable[[np.random.Generator], sj.Skyjo]


def configure_torch_worker(torch_thread_count: int):
    torch.set_num_threads(torch_thread_count)
    torch.set_num_interop_threads(1)


def play_games_locally(
    model_state_dict,
    model_settings,
    model_player_config: ContestantConfig,
    players: int,
    number_of_games: int,
    run_seed: int,
    first_game_index: int,
    start_state_generator: StartStateGenerator | None = None,
    auxiliary_objectives=None,
    fast_search_iterations: int = 0,
    full_search_probability: float = 1.0,
    concurrent_games: int = 1,
) -> list[GeneratedGame]:
    if type(concurrent_games) is not int or concurrent_games < 1:
        raise ValueError("concurrent_games must be a positive integer")
    model = models.build(
        model_settings,
        players=players,
        device="cpu",
        auxiliary_objectives=auxiliary_objectives,
    )
    model.load_state_dict(model_state_dict)
    prepared = contestants.prepare(
        model_player_config, model=model, fixed_eval_mode=True
    )
    return evaluate_concurrently(
        (
            _game_steps(
                prepared,
                players,
                run_seed,
                index,
                start_state_generator,
                fast_search_iterations,
                full_search_probability,
            )
            for index in range(first_game_index, first_game_index + number_of_games)
        ),
        concurrent_games,
    )


def _game_steps(
    prepared,
    players,
    run_seed,
    index,
    start_state_generator,
    fast_search_iterations,
    full_search_probability,
):
    seed = derive_game_seed(run_seed, index)
    streams = GameRandomStreams.from_seed(seed)
    agent = prepared.player(streams.search)
    if fast_search_iterations:
        agent = RandomizedBudgetPlayer(
            prepared,
            fast_iterations=fast_search_iterations,
            full_probability=full_search_probability,
            search_rng=streams.search,
            budget_rng=np.random.default_rng(
                derive_game_seed(run_seed, index, BUDGET_SEED_STREAM)
            ),
        )
    start = (
        None
        if start_state_generator is None
        else start_state_generator(streams.environment)
    )
    game = play.game_steps(
        players,
        start_state=start,
        environment_rng=streams.environment,
        action_rng=streams.actions,
    )
    try:
        state = next(game)
        while True:
            decision = yield from agent.decision_steps(state)
            state = game.send(decision)
    except StopIteration as completed:
        return GeneratedGame(index, seed, completed.value)
    finally:
        game.close()


def game_batch_sizes(total_games: int, games_per_task: int):
    return [
        min(games_per_task, total_games - start)
        for start in range(0, total_games, games_per_task)
    ]


def generate_iteration(
    pool,
    *,
    total_games: int,
    games_per_task: int,
    first_game_index: int,
    worker_kwargs: dict,
    progress_interval_seconds: float = 0.0,
    on_progress=None,
    on_idle=None,
) -> list[GeneratedGame]:
    """Collect actual completions; deterministic ordering is restored before replay."""
    sizes = game_batch_sizes(total_games, games_per_task)
    logger.info(
        "[SELF-PLAY] Generating %s games | %s games/task | up to %s concurrent games/worker | counts update when tasks return",
        total_games,
        games_per_task,
        min(games_per_task, worker_kwargs.get("concurrent_games", 1)),
    )
    starts = np.cumsum([0, *sizes[:-1]]).tolist()
    completed = queue.Queue()
    progress = experiment_training.GenerationProgress(
        total_games, progress_interval_seconds
    )
    if on_progress is not None:
        on_progress(0, total_games)
    for size, offset in zip(sizes, starts, strict=True):
        pool.apply_async(
            play_games_locally,
            kwds={
                **worker_kwargs,
                "number_of_games": size,
                "first_game_index": first_game_index + offset,
            },
            callback=lambda result: completed.put((True, result)),
            error_callback=lambda error: completed.put((False, error)),
        )
    generated = []
    tasks = 0
    while tasks < len(sizes):
        try:
            succeeded, result = completed.get(
                timeout=60 if on_idle is not None else None
            )
        except queue.Empty:
            on_idle()
            continue
        if not succeeded:
            raise result
        tasks += 1
        generated.extend(result)
        if on_progress is not None:
            on_progress(len(generated), total_games)
        progress.games += len(result)
        progress.decisions += sum(
            len(r.history) - 1 for g in result for r in g.result.rounds
        )
        logger.debug("[SELF-PLAY] Completed %s/%s tasks", tasks, len(sizes))
        progress.report(final=tasks == len(sizes))
    return sorted(generated, key=lambda game: game.global_game_index)
