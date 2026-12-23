import dataclasses

import numpy as np
import pytest
from helpers import NaiveQuickFinishPlayer

from skyjo.engine import game as sj
from skyjo.experiments import faceoff_replay, selfplay_bank
from skyjo.learning import targets
from skyjo.simulation import play
from skyjo.simulation.decisions import PlayerDecision
from skyjo.simulation.jobs import GameRandomStreams


class RecordedPlayer(NaiveQuickFinishPlayer):
    def get_decision(self, state, *, diagnostics=True):
        legal = sj.actions(state).astype(np.float64)
        return PlayerDecision(
            self.get_action_probabilities(state), training_policy=legal / legal.sum()
        )


@pytest.fixture(scope="module")
def pair():
    seed = (1 << 47) + 123
    rows = []
    for i, seats in enumerate((("control", "variant"), ("variant", "control"))):
        streams = GameRandomStreams.from_seed(seed)
        result = play.play_game(
            [RecordedPlayer()] * 2,
            environment_rng=streams.environment,
            action_rng=streams.actions,
        )
        rows.append((i, seed, seats, result))
    return rows


def initialize(directory):
    faceoff_replay.initialize(
        directory,
        checkpoints={r: {"sha256": r * 8} for r in ("control", "variant")},
        settings={"seed": 5, "control": {"visits": 16}, "variant": {"visits": 64}},
        expected_games=2,
    )


def test_swapped_games_roundtrip_with_real_actor_and_target_distributions(
    tmp_path, pair
):
    initialize(tmp_path)
    faceoff_replay.write_games(tmp_path, pair[1:])
    with pytest.raises(ValueError, match="Incomplete"):
        faceoff_replay.finalize(tmp_path)
    faceoff_replay.write_games(tmp_path, pair[:1])
    faceoff_replay.write_games(tmp_path, pair[1:])
    snapshot = selfplay_bank.SnapshotReplay(faceoff_replay.finalize(tmp_path))
    offset = 0
    for game_id, seed, seats, result in pair:
        provenance = snapshot.game_provenance(game_id)
        assert provenance["seats"] == list(seats)
        assert provenance["checkpoints"][seats[0]]["sha256"] == seats[0] * 8
        assert provenance["settings"]["variant"] == {"visits": 64}
        game = snapshot.read_game(game_id)
        assert game.play_seed == provenance["play_seed"] == seed
        assert game.result.final_scores == result.final_scores
        original = targets.build_training_batch(
            result, {"round_raw_score": 1.0, "round_doubled": 0.1}
        )
        recovered = targets.build_training_batch(
            game.result, faceoff_replay.AUXILIARIES
        )
        stored = snapshot.read_rows(np.arange(offset, offset + len(original)))
        for name, values in original.targets.items():
            np.testing.assert_array_equal(values, recovered.targets[name])
            np.testing.assert_array_equal(values, stored.targets[name])
        assert any(
            not np.array_equal(entry.action_probabilities, entry.training_policy)
            for r in game.result.rounds
            for entry in r.history[:-1]
        )
        offset += len(original)
    assert len(snapshot) == offset


def test_conflicting_capture_or_missing_visits_cannot_replace_published_data(
    tmp_path, pair
):
    initialize(tmp_path)
    i, seed, seats, result = pair[0]
    first = result.rounds[0]
    entry = first.history[0]._replace(training_policy=None)
    damaged = play.GameResult(
        (
            dataclasses.replace(first, history=[entry, *first.history[1:]]),
            *result.rounds[1:],
        )
    )
    with pytest.raises(ValueError, match="search training policy"):
        faceoff_replay.write_games(tmp_path, [(i, seed, seats, damaged)])
    assert not selfplay_bank.contiguous(tmp_path)
    faceoff_replay.write_games(tmp_path, pair)
    with pytest.raises(ValueError, match="Conflicting"):
        faceoff_replay.write_games(tmp_path, [(i, seed + 1, seats, result), pair[1]])
    with pytest.raises(ValueError, match="Overlapping"):
        faceoff_replay.write_games(tmp_path, pair[1:])
    assert (
        selfplay_bank.SnapshotReplay(faceoff_replay.finalize(tmp_path))
        .read_game(0)
        .play_seed
        == seed
    )
