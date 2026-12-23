"""Training pools preserve source trajectories and hold out every replay of a deal."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from helpers import NaiveQuickFinishPlayer
from typer.testing import CliRunner

import run_selfplay
from skyjo.experiments import faceoff_replay, replay_pool, selfplay_bank
from skyjo.simulation import play
from skyjo.simulation.jobs import GameRandomStreams, GeneratedGame, derive_game_seed


def game(seed, rows):
    streams = GameRandomStreams.from_seed(seed)
    result = play.play_game(
        [NaiveQuickFinishPlayer()] * 2,
        environment_rng=streams.environment,
        action_rng=streams.actions,
    )
    rounds = [
        dataclasses.replace(
            round_,
            history=[
                entry._replace(
                    trainable=(number == 0 and i < rows),
                    training_policy=entry.action_probabilities,
                )
                for i, entry in enumerate(round_.history)
            ],
        )
        for number, round_ in enumerate(result.rounds)
    ]
    return play.GameResult(tuple(rounds))


def teacher_snapshot(bank, lengths, *, mode="observed"):
    selfplay_bank.initialize_bank(bank, {"players": 2})
    games = []
    for i, length in enumerate(lengths):
        seed = derive_game_seed(17, i)
        games.append(GeneratedGame(i, seed, game(seed, length)))
    selfplay_bank.write_shard(
        bank,
        {"start": 0, "count": len(games), "checkpoint_sha256": "teacher"},
        games,
        run_seed=17,
        auxiliary_objectives=faceoff_replay.AUXILIARIES,
        auxiliary_targets={"mode": mode, "samples": 1},
    )
    path = bank / "snapshot.json"
    selfplay_bank.make_snapshot(bank, path)
    return path


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    directory = tmp_path_factory.mktemp("replays")
    teacher = teacher_snapshot(directory / "teacher", [2, 1, 3])
    arena = directory / "arena"
    faceoff_replay.initialize(
        arena,
        checkpoints={role: {"sha256": role} for role in faceoff_replay.ROLES},
        settings={"seed": 99},
        expected_games=4,
    )
    games = []
    for i, length in enumerate([1, 3, 4, 2]):
        seed = derive_game_seed(17, 1 + i // 2)
        seats = faceoff_replay.ROLES if i % 2 == 0 else faceoff_replay.ROLES[::-1]
        games.append((i, seed, seats, game(seed, length)))
    faceoff_replay.write_games(arena, games[:3])
    faceoff_replay.write_games(arena, games[3:])
    # Holding out only one seat also removes its counterpart and the teacher game.
    holdout = directory / "holdout.json"
    selfplay_bank.make_snapshot(arena, holdout, start=1, stop=2)
    return teacher, faceoff_replay.finalize(arena), holdout


def test_pool_excludes_shared_deals_and_samples_remaining_positions(sources, tmp_path):
    teacher, arena, holdout = sources
    path = tmp_path / "pool.json"
    # The arena source starts partway through its first shard.
    arena_slice = tmp_path / "arena-tail.json"
    selfplay_bank.make_snapshot(arena.parent, arena_slice, start=1)
    replay_pool.make_pool([teacher, arena_slice], path, exclude=[holdout])
    pooled = replay_pool.open_replay(path)
    assert (pooled.metadata["games"], len(pooled)) == (4, 11)
    provenance = [pooled.game_provenance(i) for i in range(4)]
    assert [p["source_game_id"] for p in provenance] == [0, 2, 2, 3]
    assert [p["bank_id"] for p in provenance] == [
        json.loads(path.read_text())["bank_id"]
        for path in (teacher, teacher, arena, arena)
    ]
    assert provenance[2]["seats"] == ["control", "variant"]
    assert provenance[3]["seats"] == ["variant", "control"]
    assert pooled.read_game(0).play_seed == derive_game_seed(17, 0)
    for i in (1, 2, 3):
        assert pooled.read_game(i).play_seed == derive_game_seed(17, 2)

    teacher_rows = selfplay_bank.SnapshotReplay(teacher).read_rows([0, 1, 3, 4, 5])
    arena_rows = selfplay_bank.SnapshotReplay(arena).read_rows([4, 5, 6, 7, 8, 9])
    indices = np.random.default_rng(729).choice(11, size=48, replace=True)
    actual = pooled.sample_batch(48, rng=np.random.default_rng(729))
    assert actual.targets.keys() == teacher_rows.targets.keys()
    for field in ("spatial_inputs", "non_spatial_inputs", "action_masks"):
        expected = np.concatenate(
            [getattr(teacher_rows, field), getattr(arena_rows, field)]
        )
        np.testing.assert_array_equal(getattr(actual, field), expected[indices])
    for name, values in actual.targets.items():
        expected = np.concatenate(
            [teacher_rows.targets[name], arena_rows.targets[name]]
        )
        np.testing.assert_array_equal(values, expected[indices])


def test_permanent_holdout_protects_both_seats_and_older_fits(
    sources, tmp_path, monkeypatch
):
    teacher, arena, single_seat = sources
    old = tmp_path / "before-holdout.json"
    replay_pool.make_pool([teacher, arena], old)
    protected = derive_game_seed(17, 1)
    monkeypatch.setattr(replay_pool, "reserved_deals", lambda: frozenset({protected}))
    for path in (single_seat, arena, teacher, old):
        # Research can still read the full histories and evaluate on these deals.
        assert len(replay_pool.open_replay(path)) > 0
        with pytest.raises(ValueError, match="held out"):
            replay_pool.open_training_replay(path)
    new = tmp_path / "after-holdout.json"
    info = replay_pool.make_pool([teacher, arena], new)
    assert [s["excluded_games"] for s in info["sources"]] == [1, 2]
    filtered = replay_pool.open_training_replay(new)
    assert info["games"] == 4
    assert all(filtered.read_game(i).play_seed != protected for i in range(4))
    with pytest.raises(ValueError, match="held-out"):
        replay_pool.make_pool([single_seat], tmp_path / "empty.json")


def test_pool_rejects_double_counting_and_conflicting_target_semantics(
    sources, tmp_path
):
    teacher, arena, _ = sources
    overlapping = tmp_path / "slice.json"
    selfplay_bank.make_snapshot(teacher.parent, overlapping, start=1)
    destination = tmp_path / "pool.json"
    with pytest.raises(ValueError):
        replay_pool.make_pool([teacher, overlapping], destination)
    resampled = teacher_snapshot(tmp_path / "resampled", [1], mode="resampled")
    with pytest.raises(ValueError):
        replay_pool.make_pool([teacher, resampled], destination)
    assert not destination.exists()
    manifest = replay_pool.make_pool([overlapping, arena], destination)
    with pytest.raises(ValueError):
        replay_pool.make_pool([teacher], destination)
    assert (
        replay_pool.open_replay(destination).metadata["fingerprint"]
        == manifest["fingerprint"]
    )

    # Substituting a different valid snapshot at a saved path must invalidate a pool.
    replacement = tmp_path / "replacement.json"
    selfplay_bank.make_snapshot(teacher.parent, replacement, stop=1)
    replacement.replace(overlapping)
    with pytest.raises(ValueError):
        replay_pool.open_replay(destination)


def test_cli_fits_a_named_pool(sources, tmp_path):
    teacher, arena, holdout = sources
    path = tmp_path / "pool.json"
    runner = CliRunner()
    created = runner.invoke(
        run_selfplay.app,
        [
            "pool",
            str(path),
            "--source",
            str(teacher),
            "--source",
            str(arena),
            "--exclude",
            str(holdout),
        ],
        catch_exceptions=False,
    )
    assert created.exit_code == 0, created.output
    config = Path(__file__).resolve().parents[1] / "configs/smoke.toml"
    learner = tmp_path / "learner"
    fitted = runner.invoke(
        run_selfplay.app,
        [
            "fit",
            str(learner),
            "--config",
            str(config),
            "--snapshot",
            str(path),
            "--steps",
            "1",
        ],
        catch_exceptions=False,
    )
    assert fitted.exit_code == 0, fitted.output
    record = json.loads((learner / "published.json").read_text())
    assert record["snapshot_fingerprint"] == json.loads(path.read_text())["fingerprint"]
    assert (record["games"], record["positions"], record["optimizer_steps"]) == (
        4,
        11,
        1,
    )
    assert record["models"]["teacher"] == 2
    assert (learner / record["checkpoint"]).is_file()


def test_boundary_rows_follow_selected_games_and_physical_seats(sources, tmp_path):
    from skyjo.experiments.boundary_replay import extract_boundaries
    from skyjo.learning.boundary_data import game_boundary_rows

    teacher, arena, holdout = sources
    pool = tmp_path / "boundary-pool.json"
    replay_pool.make_pool([teacher, arena], pool, exclude=[holdout])
    replay = replay_pool.open_replay(pool)
    extracted = extract_boundaries(pool)
    # Both seat-swapped trajectories of an included deal retain independent outcomes.
    # Holding out either trajectory removes every occurrence of that deal.
    assert len(extracted.deal_seeds) == 4
    assert len(set(extracted.deal_seeds.tolist())) == 2
    assert extracted.deal_seeds.tolist().count(derive_game_seed(17, 2)) == 3
    for idx, (start, end) in enumerate(
        zip(extracted.game_offsets[:-1], extracted.game_offsets[1:], strict=True)
    ):
        game = replay.read_game(idx)
        assert end - start == len(game.result.rounds) - 1
        np.testing.assert_array_equal(
            extracted.rows[start:end], game_boundary_rows(game.result)
        )


def test_archived_terminal_and_tie_labels_validate_settled_totals():
    import io

    from skyjo.engine import game as sj
    from skyjo.experiments.boundary_replay import _history_rows

    def archive(charged, cumulative, turns, ending):
        frame = np.zeros((len(turns), sj.GAME_SCORES + 2), dtype=np.int16)
        # Seat 1 starts with -2, seat 0 with 7. Absolute totals include this carry.
        frame[0, sj.GAME_SCORES :] = [-2, 7]
        stream = io.BytesIO()
        np.savez_compressed(
            stream,
            cumulative=cumulative,
            scores=charged,
            ending=ending,
            turn=turns,
            round_lengths=[2] * len(charged),
            game=frame,
        )
        return stream.getvalue()

    only_final = archive([[93, 1]], [[100, -1]], [1, 3], [1])
    tied = archive([[13, 47], [83, 58]], [[20, 45], [103, 103]], [1, 3, 1, 2], [1, 0])
    corrupt = archive(
        [[12, 47], [83, 58]], [[20, 45], [103, 103]], [1, 3, 1, 2], [1, 0]
    )
    stream = io.BytesIO(only_final + tied + corrupt)
    manifest = {
        "history_offsets": np.cumsum([0, len(only_final), len(tied), len(corrupt)])
    }
    assert _history_rows(stream, manifest, 0).shape == (0, 4)
    np.testing.assert_array_equal(
        _history_rows(stream, manifest, 1), [[20, 45, 1, 0.5]]
    )
    with pytest.raises(ValueError, match="round scores"):
        _history_rows(stream, manifest, 2)
