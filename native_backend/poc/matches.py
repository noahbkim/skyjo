"""Batched two-checkpoint search with the reference evaluation RNG protocol."""

import numpy as np

from skyjo.analytics.game_stats import analyze_round
from skyjo.engine import game as sj
from skyjo.experiments import faceoff_replay
from skyjo.simulation import play
from skyjo.simulation.decisions import PlayerDecision
from skyjo.simulation.jobs import GameRandomStreams

from .search import action_policy, make_batch
from .state import pack


def record_game(result, job):
    index, seed, seats = job
    variant = seats.index("variant")
    scores, winners = result.final_scores, result.winners
    counts = {
        "rounds": len(result.rounds),
        "no_progress_rounds": 0,
        "unknown_ending_rounds": 0,
        "doubled_rounds": dict.fromkeys(seats, 0),
    }
    decisions = dict.fromkeys(seats, 0)
    for round_result in result.rounds:
        for entry in round_result.history[:-1]:
            decisions[seats[sj.get_player(entry.state)]] += 1
        reason = analyze_round(round_result).ending_reason
        counts["no_progress_rounds"] += int(reason == "no_progress")
        counts["unknown_ending_rounds"] += int(reason == "unknown")
        final = round_result.history[-1].state
        _, doubled = sj.get_round_score_components(final)
        fixed = np.roll(doubled, sj.get_player(final))
        for seat, name in enumerate(seats):
            counts["doubled_rounds"][name] += int(fixed[seat])
    return {
        "seed": seed,
        "seed_index": index,
        "seats": list(seats),
        "cumulative_scores": list(scores),
        "variant_win_credit": 1.0 / len(winners) if variant in winners else 0.0,
        "control_minus_variant": scores[1 - variant] - scores[variant],
        "round_behavior": counts,
        "decisions": decisions,
    }


def play_jobs(
    inferences,
    jobs,
    *,
    config,
    iterations,
    temperature=0.0,
    concurrency=16,
    capture_dir=None,
    settlement_samples_per_visit_by_role=None,
):
    """Route every leaf to its *root actor's* model, regardless of leaf turn."""
    if set(inferences) != {"control", "variant"}:
        raise ValueError("Both contestant evaluators are required")
    if settlement_samples_per_visit_by_role is None:
        settlement_samples_per_visit_by_role = dict.fromkeys(
            inferences, config.settlement_samples_per_visit
        )
    elif settlement_samples_per_visit_by_role.keys() != inferences.keys():
        raise ValueError("Expected a settlement sample count for each contestant")
    jobs = list(jobs)
    if not jobs:
        return []
    batch = make_batch(min(concurrency, len(jobs)), config, iterations)
    remaining = iter(jobs)
    active, actors, records = {}, {}, []
    captured = []

    def set_state(slot, state):
        _game, job, player_rngs = active[slot]
        seat = sj.get_player(state)
        actors[slot] = job[2][seat]
        boundary = getattr(inferences[actors[slot]], "boundary", None)
        batch.set(
            slot,
            pack(state),
            player_rngs[seat],
            boundary,
            settlement_samples_per_visit_by_role[actors[slot]],
        )

    def fill(slot):
        job = next(remaining, None)
        if job is None:
            active.pop(slot, None)
            actors.pop(slot, None)
            batch.remove(slot)
            return
        streams = GameRandomStreams.from_seed(job[1])
        seeds = streams.search.integers(0, 2**32, size=2)
        rngs = [np.random.default_rng(int(seed)) for seed in seeds]
        game = play.game_steps(
            2, environment_rng=streams.environment, action_rng=streams.actions
        )
        active[slot] = (game, job, rngs)
        set_state(slot, next(game))

    for slot in range(min(concurrency, len(jobs))):
        fill(slot)
    try:
        while active:
            inputs = batch.advance()
            if len(inputs[0]):
                waiting = batch.pending_slots()
                values = np.empty((len(waiting), 2), np.float32)
                policies = np.empty((len(waiting), 28), np.float32)
                for role, inference in inferences.items():
                    indices = [
                        i for i, slot in enumerate(waiting) if actors[slot] == role
                    ]
                    if indices:
                        values[indices], policies[indices] = inference(
                            *(a[indices] for a in inputs)
                        )
                batch.submit(values, policies)
            for slot in batch.done():
                result = batch.result(slot)
                decision = PlayerDecision(
                    action_policy(result, temperature),
                    training_policy=result["target"]
                    if capture_dir is not None
                    else None,
                )
                game, job, _ = active[slot]
                try:
                    set_state(slot, game.send(decision))
                except StopIteration as end:
                    records.append(record_game(end.value, job))
                    if capture_dir is not None:
                        index, seed, seats = job
                        game_id = 2 * index + seats.index("control")
                        captured.append((game_id, seed, seats, end.value))
                    fill(slot)
    finally:
        for game, *_ in active.values():
            game.close()
    if captured:
        faceoff_replay.write_games(capture_dir, captured)
    return sorted(records, key=lambda r: (r["seed_index"], r["seats"][0] != "control"))
