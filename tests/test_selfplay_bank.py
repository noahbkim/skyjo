"""Frozen game banks retain full histories independently of the current learner window."""

import dataclasses

import numpy as np
import pytest
from helpers import NaiveQuickFinishPlayer

from skyjo.experiments import selfplay_bank as bank
from skyjo.learning import targets
from skyjo.simulation import play
from skyjo.simulation.jobs import GameRandomStreams, GeneratedGame, derive_game_seed

SEED = 27
MODEL = "a" * 64
OTHER_MODEL = "b" * 64
OBJECTIVES = {"round_raw_score": 1.0, "round_doubled": 0.1}
TARGETS = {"mode": "resampled", "samples": 3}


@pytest.fixture(scope="module")
def games():
    results = []
    for index in range(4):
        seed = derive_game_seed(SEED, index)
        streams = GameRandomStreams.from_seed(seed)
        result = play.play_game(
            [NaiveQuickFinishPlayer()] * 2,
            environment_rng=streams.environment,
            action_rng=streams.actions,
        )
        # Exercise distinct search/acting policies and non-trainable decisions.
        first = result.rounds[0]
        history = first.history.copy()
        history[0] = history[0]._replace(trainable=False)
        history[1] = history[1]._replace(
            training_policy=history[1].action_probabilities.copy()
        )
        results.append(
            GeneratedGame(
                index,
                seed,
                play.GameResult(
                    (dataclasses.replace(first, history=history), *result.rounds[1:])
                ),
            )
        )
    return results


def write(directory, games, model=MODEL):
    assignment = {
        "start": games[0].global_game_index,
        "count": len(games),
        "checkpoint_sha256": model,
    }
    bank.write_shard(
        directory,
        assignment,
        games,
        run_seed=SEED,
        auxiliary_objectives=OBJECTIVES,
        auxiliary_targets=TARGETS,
    )


def training_rows(game):
    return targets.build_training_batch(
        game.result,
        OBJECTIVES,
        **TARGETS,
        seed=derive_game_seed(
            SEED, game.global_game_index, targets.AUXILIARY_SEED_STREAM
        ),
        game_index=game.global_game_index,
    )


def test_replay_and_observed_histories_roundtrip(tmp_path, games, monkeypatch):
    # Revisit shards after descriptor eviction, including duplicate row IDs.
    monkeypatch.setattr(bank, "MAX_OPEN_SHARDS", 1)
    directory = tmp_path / "games"
    bank.initialize_bank(directory, {"players": 2})
    write(directory, games[:2])
    write(directory, games[2:3], OTHER_MODEL)
    path = tmp_path / "first-three.json"
    metadata = bank.make_snapshot(directory, path)
    write(directory, games[3:], MODEL)
    assert bank.SnapshotReplay(path).metadata == metadata
    assert [s["start"] for s in bank.iter_contiguous(directory, start=2)] == [2, 3]
    assert metadata["models"] == {MODEL: 2, OTHER_MODEL: 1}
    replay = bank.SnapshotReplay(path)
    expected = [training_rows(game) for game in games[:3]]
    positions = sum(map(len, expected))
    indices = [positions - 1, 0, len(expected[0]) + 2, 0]
    actual = replay.read_rows(indices)
    for name in ("spatial_inputs", "non_spatial_inputs", "action_masks"):
        np.testing.assert_array_equal(
            getattr(actual, name),
            np.concatenate([getattr(b, name) for b in expected])[indices],
        )
    for name in actual.targets:
        np.testing.assert_array_equal(
            actual.targets[name],
            np.concatenate([b.targets[name] for b in expected])[indices],
        )
    assert len(replay) == positions
    sample_ids = np.random.default_rng(92).choice(positions, size=12, replace=True)
    sample = replay.sample_batch(12, rng=np.random.default_rng(92))
    np.testing.assert_array_equal(
        sample.targets["policy"], replay.read_rows(sample_ids).targets["policy"]
    )
    recovered = replay.read_game(2)
    assert replay.game_provenance(2) == {
        "game_index": 2,
        "play_seed": recovered.play_seed,
        "target_seed": derive_game_seed(SEED, 2, targets.AUXILIARY_SEED_STREAM),
        "checkpoint_sha256": OTHER_MODEL,
        "positions": len(expected[-1]),
    }
    reconstructed = training_rows(recovered)
    persisted = replay.read_rows(np.arange(positions - len(reconstructed), positions))
    for name, array in reconstructed.targets.items():
        np.testing.assert_array_equal(array, persisted.targets[name])
    assert (recovered.global_game_index, recovered.play_seed) == (2, games[2].play_seed)
    for observed, restored in zip(
        games[2].result.rounds, recovered.result.rounds, strict=True
    ):
        assert observed.round_scores == restored.round_scores
        assert observed.cumulative_scores == restored.cumulative_scores
        assert observed.ending_player == restored.ending_player
        for original, copy in zip(observed.history, restored.history, strict=True):
            for field in dataclasses.fields(original.state):
                np.testing.assert_array_equal(
                    getattr(original.state, field.name), getattr(copy.state, field.name)
                )
            assert (original.action, original.trainable) == (
                copy.action,
                copy.trainable,
            )
            for name in ("training_policy", "action_probabilities"):
                np.testing.assert_array_equal(
                    getattr(original, name), getattr(copy, name)
                )
    with pytest.raises(IndexError):
        replay.read_game(3)


def test_retries_out_of_order_and_immutable_windows(tmp_path, games):
    directory = tmp_path / "games"
    assert bank.contiguous(directory) == []
    config = {"players": 2}
    existing = bank.initialize_bank(directory, config)
    assert bank.initialize_bank(directory, config) == existing
    with pytest.raises(ValueError, match="configuration"):
        bank.initialize_bank(directory, {"players": 4})
    dangling = directory / "shards" / ".pending-interrupted" / "shard"
    dangling.mkdir(parents=True)
    (dangling / "rows.npy").write_bytes(b"incomplete")
    write(directory, games[2:], OTHER_MODEL)
    assert bank.contiguous(directory) == []
    with pytest.raises(ValueError, match="contiguous"):
        bank.make_snapshot(directory, tmp_path / "premature", stop=4)
    write(directory, games[:2])
    write(directory, games[:2])
    with pytest.raises(ValueError, match="Conflicting"):
        write(directory, games[:2], OTHER_MODEL)
    with pytest.raises(ValueError, match="Overlapping"):
        write(directory, games[1:3])
    shards = bank.contiguous(directory)
    assert [s["count"] for s in shards] == [2, 2]
    last_game_size = shards[-1]["lengths"][-1]
    path = tmp_path / "window"
    snapshot = bank.make_snapshot(
        directory, path, start=1, stop=4, window_positions=last_game_size + 1
    )
    assert (snapshot["start"], snapshot["stop"], snapshot["positions"]) == (
        3,
        4,
        last_game_size,
    )
    assert (
        bank.SnapshotReplay(path).read_game(3).result.final_scores
        == games[3].result.final_scores
    )
    with pytest.raises(ValueError, match="immutable"):
        bank.make_snapshot(directory, path, stop=2)
    frozen = bank.make_snapshot(directory, tmp_path / "all", stop=4)
    assert frozen["games"] == 4 and frozen["positions"] > last_game_size
    assert len(bank.SnapshotReplay(tmp_path / "all")) == sum(
        s["positions"] for s in shards
    )


def test_snapshot_rejects_changed_shard_payload(tmp_path, games):
    directory = tmp_path / "games"
    bank.initialize_bank(directory, {"players": 2})
    write(directory, games[:1])
    path = tmp_path / "snapshot"
    bank.make_snapshot(directory, path)
    # A same-size modification keeps the NumPy header and every shape valid.
    rows = directory / "shards" / "000000000000" / "rows.npy"
    with rows.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)[0]
        stream.seek(-1, 2)
        stream.write(bytes([byte ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        bank.SnapshotReplay(path).read_rows([0])
