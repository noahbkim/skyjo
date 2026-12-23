"""Historical comparisons reuse the measured 99k trajectory and train one student."""

import json
import sys
import tomllib
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from skyjo.experiments import warm_start, warm_start_comparison


def test_preview_and_reuse_one_student_against_historical_checkpoints(
    tmp_path, monkeypatch
):
    recipe_path = (
        Path(__file__).resolve().parents[1] / "configs/scaled_online_repair.toml"
    )
    recipe = tomllib.loads(recipe_path.read_text())
    archive = {
        "archive": str(tmp_path / "frozen/recorded-replay.tar.zst"),
        "source_bytes": 64,
        "dataset_id": "cp26",
        "position_count": 4_194_304,
        "generation_training_positions": 876_556,
        "training_seconds": 10,
    }
    controls = {
        generation * 2_048: {
            "path": str(tmp_path / "old" / "checkpoints" / f"cp{cp}.pth"),
            "sha256": f"cp{cp}",
            "progress": {"iteration": cp, "generated_games": cp * 2_048},
            "branch_elapsed_seconds": 0,
        }
        for generation, cp in [(0, 26), (1, 27), (3, 29), (5, 31), (8, 34), (11, 37)]
    }
    history = tmp_path / warm_start.CP37_RUN
    history.mkdir(parents=True)
    recipe["replay"]["dataset_id"] = archive["dataset_id"]
    (history / "resolved-config.json").write_text(json.dumps(recipe))
    monkeypatch.setattr(warm_start, "_verify", lambda *_: None)
    monkeypatch.setattr(warm_start.archived_replay, "inspect_cp26", lambda _: archive)

    def historical_checkpoints(directory, requested, *, start_iteration):
        assert directory == history and start_iteration == 26
        return {added: controls[added] for added in requested}

    monkeypatch.setattr(
        warm_start_comparison, "checkpoint_milestones", historical_checkpoints
    )
    monkeypatch.setattr(
        warm_start, "native_backend", lambda: {"source_sha256": "native"}
    )
    monkeypatch.setitem(
        sys.modules,
        "native_backend.poc.training",
        SimpleNamespace(native_actors=lambda _: nullcontext()),
    )
    output = tmp_path / "study"
    replay = output / "inputs/cp26-replay"
    restored, launches = [], []

    @contextmanager
    def stage(*_):
        restored.append(replay)
        replay.mkdir(parents=True)
        try:
            yield replay
        finally:
            replay.rmdir()

    def launch(config_path, stage_dir, *, release_initial_dataset, **_):
        config = json.loads(config_path.read_text())
        assert Path(config["replay"]["initial_dataset"]) == replay and replay.is_dir()
        release_initial_dataset()
        assert not replay.exists()
        launches.append(config)
        run = stage_dir / "recorded-student"
        run.mkdir(parents=True)
        result = {
            "path": str(run),
            "run_id": run.name,
            "progress": {"iteration": 11, "generated_games": 22_528},
            "timings": {"time/run_seconds": 12, "time/prefit_seconds": 4},
        }
        for name, value in [
            ("run", {"status": "completed"}),
            ("input-config", config),
            ("result", result),
        ]:
            (run / f"{name}.json").write_text(json.dumps(value))
        return SimpleNamespace(to_dict=lambda: result)

    monkeypatch.setattr(warm_start.archived_replay, "staged_cp26", stage)
    monkeypatch.setattr(warm_start.selfplay_training, "launch", launch)
    compare = Mock(return_value=[])
    monkeypatch.setattr(warm_start_comparison, "compare_milestones", compare)
    monkeypatch.setattr(
        warm_start.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 * 1024**3)
    )
    study = warm_start.historical_experiment
    plan = study(tmp_path, output, iterations=11, preview=True, allow_dirty=True)
    assert plan["student_prefit_steps"] == 60_535
    assert plan["student_prefit_position_draws"] == 15_496_960
    assert plan["student_prefit_presentations_per_position"] == 15_496_960 / 4_194_304
    assert plan["prefit_checkpoint_steps"] == [8_192, 16_384, 27_393, 40_960]
    assert sum(plan["evaluation_matchup_counts"].values()) == 25
    assert plan["evaluation_total_games"] == 3_200
    assert not output.exists() and not restored and not launches
    compare.assert_not_called()
    for _ in range(2):
        study(tmp_path, output, iterations=11, preview=False, allow_dirty=True)
    (config,) = launches
    assert restored == [replay]
    assert (
        config["initial_checkpoint"] is None
        and config["replay"]["dataset_id"] == "cp26"
    )
    assert config["training"]["prefit_steps"] == plan["student_prefit_steps"]
    assert (
        config["training"]["prefit_checkpoint_steps"] == plan["prefit_checkpoint_steps"]
    )
    assert config["training"]["replay_ratio"] == 8
    assert (
        config["selfplay"]["games_per_iteration"] == 2048
        and config["budget"]["iterations"] == 11
    )
    assert config["model"]["embedding_dimensions"] == 48
    assert compare.call_args.kwargs["control_run"] == tmp_path / "old"
    assert compare.call_args.kwargs["historical_start_iteration"] == 26
    assert compare.call_args.kwargs["added_games"] == [
        0,
        2_048,
        6_144,
        10_240,
        16_384,
        22_528,
    ]
    assert compare.call_args.kwargs["prefit_steps"] == plan["prefit_checkpoint_steps"]
