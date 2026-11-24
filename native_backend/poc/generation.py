"""Persistent game slots: one pending leaf per tree, no virtual visits.

The reference game recorder and per-game RNG identities remain unchanged.
Native search owns all simulated states and returns ordinary replay policies.
"""

import time

from skyjo.simulation import play
from skyjo.simulation.decisions import PlayerDecision
from skyjo.simulation.jobs import GameRandomStreams, GeneratedGame, derive_game_seed

from .search import action_policy, make_batch
from .state import pack


def generate(
    inference,
    *,
    games,
    concurrency,
    iterations,
    config,
    temperature=0.25,
    seed=20261122,
    first_index=0,
    start_states=None,
):
    if games < 1 or concurrency < 1:
        raise ValueError("games and concurrency must be positive")
    if start_states is not None and len(start_states) != games:
        raise ValueError("start_states must contain one active state per game")
    concurrency = min(concurrency, games)
    batch = make_batch(concurrency, config, iterations)
    slots = {}
    completed = []
    next_index = first_index
    core_seconds = 0.0

    def fill(slot):
        nonlocal next_index
        if next_index >= first_index + games:
            slots.pop(slot, None)
            batch.remove(slot)
            return
        index = next_index
        next_index += 1
        game_seed = derive_game_seed(seed, index)
        streams = GameRandomStreams.from_seed(game_seed)
        game = play.game_steps(
            2,
            start_state=None
            if start_states is None
            else start_states[index - first_index],
            environment_rng=streams.environment,
            action_rng=streams.actions,
        )
        state = next(game)
        slots[slot] = (game, index, game_seed, streams)
        batch.set(slot, pack(state), streams.search)

    for slot in range(concurrency):
        fill(slot)
    try:
        while slots:
            start = time.perf_counter()
            inputs = batch.advance()
            core_seconds += time.perf_counter() - start
            if len(inputs[0]):
                values, policies = inference(*inputs)
                start = time.perf_counter()
                batch.submit(values, policies)
                core_seconds += time.perf_counter() - start
            for slot in batch.done():
                result = batch.result(slot)
                probabilities = action_policy(result, temperature)
                target = (
                    result["target"]
                    if config.target_strategy == "visits"
                    else probabilities.copy()
                )
                decision = PlayerDecision(probabilities, training_policy=target)
                game, index, game_seed, streams = slots[slot]
                try:
                    state = game.send(decision)
                    batch.set(slot, pack(state), streams.search)
                except StopIteration as end:
                    completed.append(GeneratedGame(index, game_seed, end.value))
                    fill(slot)
    finally:
        for game, *_ in slots.values():
            game.close()
    return sorted(completed, key=lambda g: g.global_game_index), {
        "native_seconds": core_seconds
    }
