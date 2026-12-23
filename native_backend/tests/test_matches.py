from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import board_state
from native_helpers import StableEvaluator, StableInference

from native_backend.poc.inference import cached_boundary
from native_backend.poc.matches import play_jobs, record_game
from skyjo.engine import game as sj
from skyjo.experiments.contestants import ContestantConfig, PreparedContestant
from skyjo.experiments.evaluation import EvaluationConfig
from skyjo.learning.boundary_inference import ScoreBoundaryEvaluator
from skyjo.learning.boundary_value import BoundaryValueModel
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


@pytest.mark.parametrize("use_boundary", [False, True])
def test_batched_faceoffs_preserve_per_seat_models_rngs_and_refilled_slots(
    use_boundary,
    monkeypatch,
):
    config = SearchConfig(c_puct=1, fpu_reduction=0, target_strategy="visits")
    settings = ContestantConfig(iterations=8, temperature=0, search=config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        head = BoundaryValueModel("mlp", 2, hidden_width=4) if use_boundary else None
    agents = {
        "control": PreparedContestant(settings, StableEvaluator()),
        "variant": PreparedContestant(
            settings,
            OtherEvaluator(),
            ScoreBoundaryEvaluator(head) if head is not None else None,
        ),
    }
    inferences = {"control": StableInference(), "variant": OtherInference()}
    inferences["variant"].boundary = cached_boundary(head)
    if use_boundary:
        # Guarantee that each role searches the same continuing settlement in the
        # swapped-seat pair. Real play must then deal and finish the full game.
        initial = board_state(
            ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)),
            phase=sj.ACTION_REPLACE,
            countdown=1,
        )
        game_steps = play.game_steps

        def from_final_turn(players, debug=False, start_state=None, **rngs):
            return game_steps(players, debug, initial, **rngs)

        monkeypatch.setattr(play, "game_steps", from_final_turn)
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
            inferences,
            jobs,
            config=config,
            iterations=8,
            concurrency=concurrency,
        )
        assert actual == expected
    if use_boundary:
        assert inferences["variant"].boundary.cache_info().misses > 0


@pytest.mark.parametrize("backend", ["native", "torch"])
def test_real_checkpoint_faceoffs_preserve_records_across_spawned_workers(
    backend, rich_checkpoint, tmp_path
):
    from native_backend.poc.continuation_audit import same
    from native_backend.poc.evaluation import evaluate_checkpoints
    from skyjo.experiments.selfplay_bank import SnapshotReplay
    from skyjo.learning.checkpoint import capture_rng_state

    inputs = Path(__file__).resolve().parents[1] / "inputs"
    config = EvaluationConfig(
        control=ContestantConfig(
            checkpoint=str(inputs / "checkpoint.pth"), iterations=4
        ),
        variant=ContestantConfig(checkpoint=str(rich_checkpoint), iterations=4),
        seed_count=1,
        seed=17,
        workers=1,
        threads=1,
    )
    before = capture_rng_state()
    serial = evaluate_checkpoints(config, inference_backend=backend)
    # Request the pool path; this tiny two-game task needs only one actual worker.
    spawned = evaluate_checkpoints(
        replace(config, workers=2),
        inference_backend=backend,
        capture_dir=tmp_path / "replay",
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
    replay = SnapshotReplay(spawned.training_snapshot)
    assert replay.metadata["games"] == 2
    for i, summary in enumerate(spawned.games):
        game = replay.read_game(i)
        assert game.play_seed == summary["seed"]
        assert list(game.result.final_scores) == summary["cumulative_scores"]
        decisions = [
            entry for round_ in game.result.rounds for entry in round_.history[:-1]
        ]
        assert all(np.count_nonzero(e.action_probabilities) == 1 for e in decisions)
        assert any(np.count_nonzero(e.training_policy) > 1 for e in decisions)
        offset = sum(replay.game_provenance(j)["positions"] for j in range(i))
        rows = replay.read_rows(offset + np.arange(len(decisions)))
        np.testing.assert_array_equal(
            rows.targets["policy"], [e.training_policy for e in decisions]
        )
