import json
from functools import partial
from pathlib import Path

import pytest

from native_backend import run_native_training
from native_backend.poc.continuation_audit import digest, same
from native_backend.poc.training import play_games_locally
from skyjo.experiments import generation, selfplay_training
from skyjo.experiments.artifacts import RunArtifacts
from skyjo.learning.checkpoint import decode_checkpoint


@pytest.mark.parametrize("backend", ["native", "torch"])
def test_native_actor_feeds_frozen_learner_and_continues_optimizer_and_replay(
    tmp_path, monkeypatch, backend
):
    """Two tiny real fits catch actor/target/pool/continuation wiring failures."""
    monkeypatch.setattr(
        generation,
        "play_games_locally",
        partial(play_games_locally, inference_backend=backend),
    )
    monkeypatch.setattr(RunArtifacts, "save_replay", RunArtifacts.save_replay)
    repo = Path(selfplay_training.__file__).resolve().parents[3]
    config = {
        "name": "native-integration-smoke",
        "seed": 571,
        "players": 2,
        "model": {
            "name": "equivariant_rich_board_v1",
            "embedding_dimensions": 8,
            "global_state_embedding_dimensions": 16,
            "num_heads": 1,
            "policy_normalization": "groups",
        },
        "training": {
            "batch_size": 256,
            "replay_ratio": 0.001,
            "learn_rate": 0.001,
            "learn_rate_final": 0.0001,
        },
        "auxiliary_objectives": {"round_raw_score": 1.0, "round_doubled": 0.1},
        "selfplay": {
            "games_per_iteration": 2,
            "games_per_task": 2,
            "concurrent_games": 2,
        },
        "search": {
            "iterations": 8,
            "target_strategy": "visits",
            "action_strategy": "visits",
            "action_softmax_temperature": 0.25,
            "dirichlet_epsilon": 0.25,
        },
        "replay": {"capacity": 8192},
        "budget": {"iterations": 1},
        "execution": {"device": "cpu", "workers": 1, "threads_per_worker": 1},
        "validation": {"concept_interval": 0},
    }

    def launch(name):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(config))
        if config.get("initial_checkpoint"):
            audit = tmp_path / "audit"
            replay = Path(config["replay"]["initial_dataset"])
            receipt = run_native_training.launch(
                path, tmp_path / name, audit, prepare_only=True
            )
            contents = receipt.read_bytes()
            preflight = json.loads(contents)
            assert preflight["replay_array_sha256"]["targets/value.npy"] == digest(
                replay / "targets/value.npy"
            )
            assert preflight["replay_bytes"] == sum(
                p.stat().st_size for p in replay.rglob("*") if p.is_file()
            )
            with pytest.raises(FileExistsError):
                run_native_training.launch(
                    path, tmp_path / name, audit, prepare_only=True
                )
            assert receipt.read_bytes() == contents
            original_actor, original_save = (
                generation.play_games_locally,
                RunArtifacts.save_replay,
            )
            result = run_native_training.launch(
                path, tmp_path / name, audit, inference_backend=backend
            )
            assert generation.play_games_locally is original_actor
            assert RunArtifacts.save_replay is original_save
            assert (
                json.loads((audit / "backend-selection.json").read_text())["inference"]
                == backend
            )
            assert json.loads((audit / "restore-verification.json").read_text())[
                "passed"
            ]
            return result.path
        return selfplay_training.launch(
            path, tmp_path / name, repository=repo, allow_dirty=True
        ).path

    parent = launch("parent")
    parent_checkpoint = parent / "checkpoints/checkpoint_000001.pth"
    saved = decode_checkpoint(parent_checkpoint)
    config["initial_checkpoint"] = str(parent_checkpoint)
    config["replay"]["initial_dataset"] = str(parent / "data/replay")
    child = launch("child")
    restored = decode_checkpoint(child / "checkpoints/checkpoint_000000.pth")
    for key in (
        "model_state_dict",
        "sampling_rng_state",
        "rng_state",
        "progress",
        "continuation_state",
    ):
        assert same(saved[key], restored[key]), key
    assert same(
        saved["optimizer_state_dict"]["state"],
        restored["optimizer_state_dict"]["state"],
    )
    final = decode_checkpoint(child / "checkpoints/checkpoint_000002.pth")
    assert final["progress"]["generated_games"] == 4
    assert (
        final["progress"]["optimizer_steps"] > saved["progress"]["optimizer_steps"] > 0
    )
    assert final["continuation_state"]["next_game_index"] == 4
    manifest = json.loads((child / "data/replay/manifest.json").read_text())
    assert manifest["game_count"] == 4
    assert {s["name"] for s in manifest["target_specs"]} == {
        "value",
        "policy",
        "round_raw_score",
        "round_doubled",
    }
