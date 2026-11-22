import numpy as np
from skyjo.experiments.contestants import ContestantConfig, PreparedContestant
from skyjo.search.configuration import SearchConfig
from skyjo.search.evaluator import Prediction
from skyjo.simulation import play
from skyjo.simulation.jobs import GameRandomStreams
from test_generation import StableInference
from test_search import StableEvaluator

from poc.matches import play_jobs, record_game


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
