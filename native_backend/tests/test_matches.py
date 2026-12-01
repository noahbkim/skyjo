from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from poc.matches import play_jobs, record_game
from test_generation import StableInference
from test_search import StableEvaluator

from skyjo.experiments.contestants import ContestantConfig, PreparedContestant
from skyjo.experiments.evaluation import EvaluationConfig
from skyjo.search.configuration import SearchConfig
from skyjo.search.evaluator import Prediction
from skyjo.simulation import play
from skyjo.simulation.jobs import GameRandomStreams


class OtherInference(StableInference):
    def __call__(self, *arrays):
        values, policy = super().__call__(*arrays)
        policy *= np.linspace(2, 1, 28, dtype=np.float32)
        policy /= policy.sum(1, keepdims=True)
        return values[:, ::-1].copy(), policy


class OtherEvaluator(StableEvaluator):
    def evaluate(self, states):
        predictions = super().evaluate(states)
        result = []
        for p in predictions:
            policy = p.policy * np.linspace(2, 1, 28, dtype=np.float32)
            policy /= policy.sum()
            result.append(Prediction(p.value[::-1].copy(), policy))
        return result


def test_batched_faceoffs_preserve_per_seat_models_rngs_and_refilled_slots():
    config = SearchConfig(c_puct=1, fpu_reduction=0, target_strategy="visits")
    settings = ContestantConfig(iterations=8, temperature=0, search=config)
    agents = {
        "control": PreparedContestant(settings, StableEvaluator()),
        "variant": PreparedContestant(settings, OtherEvaluator()),
    }
    jobs = [
        (i, seed, seats)
        for i, seed in enumerate((211, 817))
        for seats in (("control", "variant"), ("variant", "control"))
    ]
    expected = []
    for job in jobs:
        streams = GameRandomStreams.from_seed(job[1])
        seeds = streams.search.integers(0, 2**32, size=2)
        players = [
            agents[name].player(np.random.default_rng(int(seed)))
            for name, seed in zip(job[2], seeds, strict=True)
        ]
        result = play.play_game(
            players, environment_rng=streams.environment, action_rng=streams.actions
        )
        expected.append(record_game(result, job))
    for concurrency in (1, 3):
        actual = play_jobs(
            {"control": StableInference(), "variant": OtherInference()},
            jobs,
            config=config,
            iterations=8,
            concurrency=concurrency,
        )
        assert actual == expected


@pytest.mark.parametrize("backend", ["native", "torch"])
def test_real_checkpoint_faceoffs_preserve_records_across_spawned_workers(
    backend, rich_checkpoint
):
    from poc.continuation_audit import same
    from poc.evaluation import evaluate_checkpoints

    from skyjo.learning.checkpoint import capture_rng_state

    inputs = Path(__file__).resolve().parents[1] / "inputs"
    config = EvaluationConfig(
        control=ContestantConfig(
            checkpoint=str(inputs / "checkpoint.pth"), iterations=2
        ),
        variant=ContestantConfig(checkpoint=str(rich_checkpoint), iterations=2),
        seed_count=1,
        seed=17,
        workers=1,
        threads=1,
    )
    before = capture_rng_state()
    serial = evaluate_checkpoints(config, inference_backend=backend)
    # Request the pool path; this tiny two-game task needs only one actual worker.
    spawned = evaluate_checkpoints(
        replace(config, workers=2), inference_backend=backend
    )
    assert spawned.games == serial.games
    report = serial.to_dict()
    assert report["round_behavior"]["rounds"] == sum(
        game["round_behavior"]["rounds"] for game in serial.games
    )
    assert report["games_per_second"] == len(serial.games) / serial.seconds
    assert same(capture_rng_state(), before)
    assert [g["seats"] for g in serial.games] == [
        ["control", "variant"],
        ["variant", "control"],
    ]
    assert {g["inference_backend"] for g in serial.games} == {backend}
