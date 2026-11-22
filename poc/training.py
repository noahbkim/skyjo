"""Opt-in actor adapter; the frozen learner, replay and persistence stay in use."""

import logging
import time
from contextlib import contextmanager
from functools import partial

from skyjo.experiments.contestants import ContestantConfig
from skyjo.learning import models

from .generation import generate
from .inference import Inference, InferenceBackend


def play_games_locally(
    model_state_dict,
    model_settings,
    model_player_config: ContestantConfig,
    players,
    number_of_games,
    run_seed,
    first_game_index,
    start_state_generator=None,
    auxiliary_objectives=None,
    fast_search_iterations=0,
    full_search_probability=1.0,
    concurrent_games=1,
    *,
    inference_backend="native",
):
    """Match the existing worker contract, including global game identities."""
    if (
        players != 2
        or start_state_generator is not None
        or fast_search_iterations != 0
        or full_search_probability != 1.0
        or model_player_config.mode != "search"
        or model_player_config.boundary_checkpoint is not None
    ):
        raise ValueError("Native actors require standard two-player full-budget search")
    model = models.build(
        model_settings,
        players=players,
        device="cpu",
        auxiliary_objectives=auxiliary_objectives,
    )
    model.load_state_dict(model_state_dict, strict=True)
    inference = Inference(model, backend=inference_backend)
    started = time.perf_counter()
    generated, timings = generate(
        inference,
        games=number_of_games,
        concurrency=concurrent_games,
        iterations=model_player_config.iterations,
        config=model_player_config.search,
        temperature=model_player_config.temperature,
        seed=run_seed,
        first_index=first_game_index,
    )
    positions = sum(len(r.history) - 1 for g in generated for r in g.result.rounds)
    logging.getLogger(__name__).info(
        "[NATIVE] inference_backend=%s first_game=%s games=%s positions=%s seconds=%.3f inference=%.3f core=%.3f",
        inference.backend.value,
        first_game_index,
        len(generated),
        positions,
        time.perf_counter() - started,
        inference.seconds,
        timings["native_seconds"],
    )
    return generated


@contextmanager
def native_actors(inference_backend="native"):
    """Scope the frozen runner adapter to one launch, including failed launches.

    The pool pickles a top-level worker plus an explicit backend argument;
    spawned processes never depend on inheriting a parent's patched globals.
    """
    from skyjo.experiments import generation

    backend = InferenceBackend(inference_backend).value
    original = generation.play_games_locally
    generation.play_games_locally = partial(
        play_games_locally, inference_backend=backend
    )
    try:
        yield
    finally:
        generation.play_games_locally = original
