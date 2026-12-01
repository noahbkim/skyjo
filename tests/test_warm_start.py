"""Replay and checkpoint handoff across the shared generation and both branches."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from helpers import NaiveQuickFinishPlayer

from skyjo.experiments import (
    experiment_config,
    runs,
    selfplay_training,
    warm_start,
    warm_start_comparison,
)
from skyjo.learning.checkpoint import decode_checkpoint
from skyjo.simulation import play
from skyjo.simulation.jobs import GeneratedGame


def test_add_control_to_completed_warm_start(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    recipe = experiment_config.load_configuration(repo / "configs/smoke.toml")[1]
    recipe["selfplay"]["games_per_iteration"] = 1
    recipe["validation"]["concept_interval"] = 0
    # Keep the four fits small while exercising real training and persistence.
    game = play.play_game(
        [NaiveQuickFinishPlayer(), NaiveQuickFinishPlayer()],
        environment_rng=np.random.default_rng(10),
        action_rng=np.random.default_rng(11),
    )
    generated = []

    def generate(pool, *, first_game_index, total_games, **kwargs):
        assert total_games == 1
        generated.append(first_game_index)
        return [GeneratedGame(first_game_index, first_game_index, game)]

    monkeypatch.setattr(selfplay_training.mp, "Pool", lambda **kwargs: nullcontext())
    monkeypatch.setattr(selfplay_training, "generate_iteration", generate)
    config = tmp_path / "parent.json"
    config.write_text(json.dumps(recipe))
    parent = selfplay_training.launch(
        config, tmp_path / "parent", repository=repo, allow_dirty=True
    )
    manifest = parent.path / "data/replay/manifest.json"
    targets = {
        "checkpoint_sha256": runs.file_digest(parent.checkpoint.path),
        "replay_dataset_id": json.loads(manifest.read_text())["dataset_id"],
        "file_sha256": {"manifest.json": runs.file_digest(manifest)},
    }
    monkeypatch.setattr(
        warm_start,
        "teacher_inputs",
        lambda _: (parent.checkpoint.path, recipe, targets),
    )
    monkeypatch.setattr(
        warm_start, "native_backend", lambda: {"backend": "cpu fixture"}
    )
    monkeypatch.setitem(
        sys.modules,
        "native_backend.poc.training",
        SimpleNamespace(native_actors=lambda _: nullcontext()),
    )
    monkeypatch.setattr(
        warm_start_comparison,
        "compare_milestones",
        lambda **kwargs: kwargs["added_games"],
    )

    output = tmp_path / "study"
    student_only = warm_start.experiment(
        repo, output, "student", iterations=1, allow_dirty=True
    )
    paired = warm_start.experiment(
        repo, output, "paired", iterations=1, allow_dirty=True
    )
    assert paired["shared_run"] == student_only["shared_run"]
    assert paired["arms"]["student"] == student_only["arms"]["student"]
    assert generated == [0, 1, 2, 2]  # parent, shared, student, control
    assert paired["comparison"] == [0, 1]
    costs = json.loads(paired["costs"].read_text())
    student_cost = costs["arms"]["student"]
    control_cost = costs["arms"]["control"]
    assert (
        student_cost["online_generated_games"]
        == control_cost["online_generated_games"]
        == 1
    )
    assert student_cost["attributed_seconds_from_cp37"] == (
        costs["shared_elapsed_seconds"]
        + student_cost["branch_elapsed_seconds"]
        - costs["small_model_first_fit_seconds"]
    )
    assert control_cost["attributed_seconds_from_cp37"] == (
        costs["shared_elapsed_seconds"] + control_cost["branch_elapsed_seconds"]
    )

    shared = Path(paired["shared_run"])
    shared_result = json.loads((shared / "result.json").read_text())
    shared_checkpoint = decode_checkpoint(
        Path(shared_result["checkpoint"]["absolute_path"])
    )
    source_id = json.loads((shared / "data/replay/manifest.json").read_text())[
        "dataset_id"
    ]
    student, control = (paired["arms"][name] for name in ("student", "control"))
    for arm in (student, control):
        replay = json.loads((arm / "input-config.json").read_text())["replay"]
        assert Path(replay["initial_dataset"]) == shared / "data/replay"
        assert replay["dataset_id"] == source_id
    student_start = decode_checkpoint(student / "checkpoints/checkpoint_000000.pth")
    assert student_start["progress"]["generated_games"] == 0
    steps = shared_result["progress"]["additional_optimizer_steps"]
    assert student_start["progress"]["optimizer_steps"] == steps > 0
    assert (
        student_start["configuration"]["replay_prefit"]["source_dataset_id"]
        == source_id
    )
    control_start = decode_checkpoint(control / "checkpoints/checkpoint_000000.pth")
    assert control_start["progress"] == shared_checkpoint["progress"]
    torch.testing.assert_close(
        control_start["optimizer_state_dict"], shared_checkpoint["optimizer_state_dict"]
    )
    torch.testing.assert_close(
        control_start["model_state_dict"], shared_checkpoint["model_state_dict"]
    )
