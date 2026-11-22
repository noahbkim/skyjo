"""Opt-in actor adapter; the frozen learner, replay and persistence stay in use."""

import logging
import time

from skyjo.experiments.contestants import ContestantConfig
from skyjo.learning import models

from .generation import generate
from .inference import Inference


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
    inference = Inference(model, native=True)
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
        "[NATIVE] first_game=%s games=%s positions=%s seconds=%.3f inference=%.3f core=%.3f",
        first_game_index,
        len(generated),
        positions,
        time.perf_counter() - started,
        inference.seconds,
        timings["native_seconds"],
    )
    return generated


def install():
    """The pool pickles this module's worker; child processes import it normally."""
    from skyjo.experiments import generation

    generation.play_games_locally = play_games_locally
