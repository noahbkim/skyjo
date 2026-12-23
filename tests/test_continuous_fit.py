"""Fit and resume real students against the persisted, whole-game replay interface."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from helpers import NaiveQuickFinishPlayer

from skyjo.experiments import continuous_fit, selfplay_bank
from skyjo.learning import checkpoint, train
from skyjo.simulation import play
from skyjo.simulation.jobs import GeneratedGame, derive_game_seed


@pytest.fixture
def student_bank(tmp_path):
    bank = tmp_path / "bank"
    selfplay_bank.initialize_bank(bank, {"players": 2})
    result = play.play_game(
        [NaiveQuickFinishPlayer()] * 2,
        environment_rng=np.random.default_rng(7),
        action_rng=np.random.default_rng(8),
    )
    games = []
    for idx, length in enumerate((2, 3, 1, 4)):
        rounds = []
        for number, round_ in enumerate(result.rounds):
            history = [
                entry._replace(trainable=(number == 0 and i < length))
                for i, entry in enumerate(round_.history)
            ]
            rounds.append(dataclasses.replace(round_, history=history))
        selected = dataclasses.replace(result, rounds=tuple(rounds))
        games.append(GeneratedGame(idx, derive_game_seed(9, idx), selected))
    selfplay_bank.write_shard(
        bank,
        {"start": 0, "count": len(games), "checkpoint_sha256": "teacher"},
        games,
        run_seed=9,
        auxiliary_objectives={},
        auxiliary_targets={},
    )
    config = tmp_path / "student.json"
    config.write_text(
        json.dumps(
            {
                "model": {
                    "embedding_dimensions": 4,
                    "global_state_embedding_dimensions": 8,
                },
                "training": {
                    "batch_size": 2,
                    "learn_rate_final": 0.0001,
                    "gradient_diagnostic": True,
                },
            }
        )
    )
    return config, bank


def test_manual_resume_restores_sampler_adam_and_cosine_offset(
    student_bank, tmp_path, monkeypatch
):
    config, bank = student_bank
    path = tmp_path / "all.json"
    selfplay_bank.make_snapshot(bank, path)
    options = {"snapshot": path, "steps": 5, "recovery_steps": 2}
    uninterrupted = continuous_fit.fit(config, tmp_path / "reference", **options)
    out = tmp_path / "interrupted"
    real_step = train.train_step

    def interrupt(*args, **kwargs):
        if (out / "recovery.pth").exists():
            raise KeyboardInterrupt
        return real_step(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(train, "train_step", interrupt)
        with pytest.raises(KeyboardInterrupt):
            continuous_fit.fit(config, out, **options)
    assert not (out / "published.json").exists()
    status = json.loads((out / "progress.json").read_text())
    assert (status["step"], status["steps"]) == (2, 5)
    actual = continuous_fit.fit(config, out, **options)
    assert continuous_fit.fit(config, out, **options) == actual
    assert actual["mean_losses"] == uninterrupted["mean_losses"]
    assert actual["gradient_scales"]["core_weighted_norm"] > 0
    a = checkpoint.decode_checkpoint(out / actual["checkpoint"])
    b = checkpoint.decode_checkpoint(
        tmp_path / "reference" / uninterrupted["checkpoint"]
    )
    for key in ("progress", "sampling_rng_state"):
        assert a[key] == b[key]
    for key in ("model_state_dict", "optimizer_state_dict"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert actual["fit_seconds"] > 0
    # A new output accepts a genuinely additional budget and inherits counters.
    branch = continuous_fit.fit(
        config,
        tmp_path / "branch",
        snapshot=path,
        steps=1,
        initial_checkpoint=out / actual["checkpoint"],
    )
    assert branch["optimizer_steps"] == 6
    assert branch["fits"] == 1
    assert branch["parent_sha256"] == actual["sha256"]


def test_position_threshold_and_ratio_use_fresh_rows_across_window(
    student_bank, tmp_path
):
    config, bank = student_bank
    out = tmp_path / "learner"
    options = {
        "bank": bank,
        "every_positions": 4,
        "replay_ratio": 0.6,
        "window_positions": 5,
    }
    first = continuous_fit.fit(config, out, max_fits=1, **options)
    assert (first["consumed_games"], first["fresh_positions"], first["steps"]) == (
        2,
        5,
        1,
    )
    final = continuous_fit.fit(config, out, max_fits=2, **options)
    assert (final["consumed_games"], final["consumed_positions"]) == (4, 10)
    assert (final["games"], final["positions"], final["fresh_positions"]) == (2, 5, 5)
    assert final["steps"] == 2
    assert final["optimizer_steps"] == 3


def test_game_threshold_carries_subbatch_credit_without_forcing_updates(
    student_bank, tmp_path
):
    config, bank = student_bank
    options = {"bank": bank, "every_games": 1, "replay_ratio": 0.5}
    first = continuous_fit.fit(config, tmp_path / "student", max_fits=1, **options)
    assert (first["consumed_games"], first["steps"], first["mean_losses"]) == (1, 0, {})
    second = continuous_fit.fit(config, tmp_path / "student", max_fits=2, **options)
    assert (second["consumed_games"], second["optimizer_steps"]) == (2, 1)


def test_republish_after_interruption_preserves_the_completed_fit(
    student_bank, tmp_path, monkeypatch
):
    config, bank = student_bank
    out = tmp_path / "learner"
    options = {"bank": bank, "every_games": 2, "steps": 2, "max_fits": 1}
    write = continuous_fit._atomic_json

    def interrupt_pointer(path, value):
        if path.name == "published.json":
            raise KeyboardInterrupt
        write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(continuous_fit, "_atomic_json", interrupt_pointer)
        with pytest.raises(KeyboardInterrupt):
            continuous_fit.fit(config, out, **options)
    receipt = json.loads((out / "fits/000001.json").read_text())
    assert not (out / "published.json").exists()

    def unexpected_step(*args, **kwargs):
        pytest.fail("Publication attempted to train the completed fit twice")

    monkeypatch.setattr(train, "train_step", unexpected_step)
    assert continuous_fit.fit(config, out, **options) == receipt


@pytest.mark.parametrize("start_mode", ["initial_checkpoint", "bootstrap_checkpoint"])
def test_archived_sources_are_unneeded_after_durable_recovery(
    student_bank, tmp_path, monkeypatch, start_mode
):
    config, bank = student_bank
    snapshot = tmp_path / "data.json"
    selfplay_bank.make_snapshot(bank, snapshot)
    parent = continuous_fit.fit(config, tmp_path / "parent", snapshot=snapshot, steps=1)
    source = tmp_path / "parent" / parent["checkpoint"]
    historical = tmp_path / "historical.json"
    historical.write_text(
        json.dumps(
            {
                "extends": config.name,
                start_mode: str(source),
                "replay": {
                    "initial_dataset": "archived-replay",
                    "dataset_id": "historical",
                },
                "search": {"boundary_value_checkpoint": "archived-search.pth"},
                "training": {
                    "prefit_steps": 10_000,
                    "prefit_checkpoint_steps": [5_000],
                },
                "selfplay": {"games_per_task": 0},
                "derived": {"schema": "no-longer-current"},
            }
        )
    )
    output = tmp_path / "child"
    options = {"snapshot": snapshot, "steps": 2, "recovery_steps": 1}
    step = train.train_step

    def archive_parent_after_recovery(*args, **kwargs):
        if (output / "recovery.pth").exists():
            source.rename(tmp_path / "archived-parent.pth")
            raise KeyboardInterrupt
        return step(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(train, "train_step", archive_parent_after_recovery)
        with pytest.raises(KeyboardInterrupt):
            continuous_fit.fit(historical, output, **options)
    result = continuous_fit.fit(historical, output, **options)
    assert result["optimizer_steps"] == (3 if start_mode == "initial_checkpoint" else 2)
    assert result["parent_sha256"] == parent["sha256"]
    assert continuous_fit.fit(historical, output, **options) == result
    with pytest.raises(FileNotFoundError):
        continuous_fit.fit(historical, tmp_path / "fresh-output", **options)
