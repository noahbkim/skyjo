"""Monitoring must expose evidence without changing the learning experiment."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from skyjo.experiments import (
    evaluation,
    experiment_config,
    selfplay_training,
    training_validation,
    validation_lineage,
)
from skyjo.experiments.run_progress import RunProgress
from skyjo.experiments.training_budget import TrainingBudget
from skyjo.experiments.validation_config import RoutineValidationConfig
from skyjo.experiments.validation_panels import prediction_metrics
from skyjo.learning import checkpoint

ROOT = Path(__file__).resolve().parents[1]


def pair(index, credit=0.5, margin=0):
    return [
        {
            "seed_index": index,
            "seed": index + 42,
            "seats": seats,
            "variant_win_credit": credit,
            "control_minus_variant": margin,
        }
        for seats in [("control", "variant"), ("variant", "control")]
    ]


def test_intervals_resample_complete_pairs_and_preserve_ties():
    games = pair(0, 0.5, 3) + pair(1, 0.5, 3)
    result = evaluation.paired_summary(games, seed=7)
    assert result["variant_win_credit"] == 0.5
    assert result["win_credit_ci95"] == [0.5, 0.5]
    assert result["score_margin_ci95"] == [3.0, 3.0]
    assert evaluation.paired_summary(list(reversed(games)), seed=7) == result
    with pytest.raises(ValueError, match="Incomplete"):
        evaluation.paired_summary(games[:-1])
    # Seat outcomes within a pair are dependent, not two bootstrap units.
    games[0]["variant_win_credit"] = 0
    games[1]["variant_win_credit"] = 1
    assert evaluation.paired_summary(games)["win_credit_ci95"] == [0.5, 0.5]


def test_prediction_units_ordering_and_equal_game_weight():
    data = {
        "game_id": np.array([7, 7, 9]),
        "value": np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
        "round_raw_score": np.zeros((3, 2)),
        "round_doubled": np.zeros((3, 2)),
        "target_points": np.zeros(3),
    }
    predictions = {
        "value": np.array([[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]]),
        "round_raw_score": np.array([[3.0, 0.0], [3.0, 0.0], [1.0, 1.0]]),
        "round_doubled": np.zeros((3, 2)),
    }
    metrics = prediction_metrics(predictions, data)
    assert metrics["value_brier"] == pytest.approx(0.625)
    assert metrics["doubling_bce"] == pytest.approx(np.log(2))
    assert metrics["raw_score_mae_points"] == pytest.approx(180.0)
    assert sum(b["weight"] for b in metrics["calibration"]) == pytest.approx(1)
    fixed = prediction_metrics(predictions, data, fixed_score=True)
    assert fixed["mae_points"] == pytest.approx(
        72.0
    )  # Opponent only; game 9 has half the weight.
    absent = prediction_metrics({"value": predictions["value"]}, data)
    assert "round_raw_score" in absent["not_applicable"]
    assert (
        "fixed_score"
        in prediction_metrics({}, data, fixed_score=True)["not_applicable"]
    )


def test_lineage_uses_exact_parent_iterations_and_checks_hashes(tmp_path):
    folder = tmp_path / "parent"
    (folder / "checkpoints").mkdir(parents=True)
    records = []
    refs = {}
    for iteration in [0, 1, 5, 9]:
        path = folder / f"checkpoints/{iteration}.pth"
        path.write_bytes(str(iteration).encode())
        refs[iteration] = validation_lineage.reference(path, iteration)
        records.append(
            {
                "kind": "registered",
                "artifact_kind": "checkpoint",
                "path": str(path.relative_to(folder)),
                "sha256": refs[iteration]["sha256"],
                "progress": {"iteration": iteration},
            }
        )
    (folder / "artifacts.jsonl").write_text("\n".join(map(json.dumps, records)))
    parent = SimpleNamespace(
        progress=SimpleNamespace(iteration=5),
        payload={"continuation_state": {}},
        provenance={
            "checkpoint_path": refs[5]["path"],
            "checkpoint_sha256": refs[5]["sha256"],
        },
    )
    history = validation_lineage.parent_history(parent, 5)
    assert [r["iteration"] for r in history] == [0, 1, 5]
    assert validation_lineage.opponent(history, 6, 1) == refs[5]
    assert validation_lineage.opponent(history, 6, 5) == refs[1]
    assert validation_lineage.opponent(history, 5, 1) is None
    Path(refs[1]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        validation_lineage.opponent(history, 6, 5)
    Path(refs[1]["path"]).unlink()
    assert validation_lineage.opponent(history, 6, 5) is None


def test_live_status_does_not_invent_progress_during_idle(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        "skyjo.experiments.run_progress.time.perf_counter", lambda: clock[0]
    )
    monitor = RunProgress(tmp_path, TrainingBudget(1, 0, started=100), enabled=True)
    monitor.phase("generation", 1)
    clock[0] += 60
    monitor.progress(10, 100, "games")
    before = json.loads((tmp_path / "status.json").read_text())
    assert before["work"]["eta_seconds"] is None
    assert before["work"]["per_second"] == pytest.approx(10 / 60)
    clock[0] += 60
    monitor.idle()
    after = json.loads((tmp_path / "status.json").read_text())
    assert after["work"] == before["work"]
    assert after["last_work_completed_at"] == before["last_work_completed_at"]
    clock[0] += 60
    monitor.progress(25, 100, "games")
    current = json.loads((tmp_path / "status.json").read_text())
    assert current["work"]["counting"] == "returned task results"
    assert current["work"]["eta_seconds"] == pytest.approx(540.0)


def config(enabled=True, iterations=2):
    value = experiment_config.load_configuration(ROOT / "configs/smoke.toml")[1]
    value.pop("derived")
    value["selfplay"]["games_per_iteration"] = 1
    value["budget"]["iterations"] = iterations
    value["validation"]["routine"].update(
        enabled=enabled, games=2, workers=1, tactical=False, greedy_policy_interval=2
    )
    return value


def launch(directory, settings):
    directory.mkdir()
    path = directory / "input.json"
    path.write_text(json.dumps(settings))
    return selfplay_training.launch(
        path, directory / "runs", repository=ROOT, allow_dirty=True
    )


def load_result(result):
    return checkpoint.decode_checkpoint(result.checkpoint.path)


def assert_learning_equal(left, right):
    for key in [
        "model_state_dict",
        "optimizer_state_dict",
        "progress",
    ]:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    assert left["sampling_rng_state"] == right["sampling_rng_state"]
    assert left["rng_state"]["python"] == right["rng_state"]["python"]
    for a, b in zip(
        left["rng_state"]["numpy"], right["rng_state"]["numpy"], strict=True
    ):
        np.testing.assert_array_equal(a, b)
    for key in ("torch_cpu", "torch_cuda"):
        torch.testing.assert_close(
            left["rng_state"][key], right["rng_state"][key], rtol=0, atol=0
        )


def test_validation_is_observational_and_continuation_keeps_relative_opponents(
    tmp_path,
):
    # Real generation, optimizer, component games, and continuation, at tiny budgets.
    plain = launch(tmp_path / "plain", config(False))
    monitored = launch(tmp_path / "monitored", config())
    assert_learning_equal(load_result(plain), load_result(monitored))
    for name in [
        "spatial_inputs",
        "non_spatial_inputs",
        "action_masks",
        "targets/value",
        "targets/policy",
    ]:
        np.testing.assert_array_equal(
            np.load(plain.path / f"data/replay/{name}.npy"),
            np.load(monitored.path / f"data/replay/{name}.npy"),
        )
    first = launch(tmp_path / "first", config(iterations=1))
    child_config = config(iterations=1)
    child_config["initial_checkpoint"] = str(first.checkpoint.path)
    child_config["replay"]["initial_dataset"] = str(first.path / "data/replay")
    child = launch(tmp_path / "child", child_config)
    assert_learning_equal(load_result(monitored), load_result(child))
    summary = json.loads(
        (child.path / "metrics/validation/000002/summary.json").read_text()
    )
    matches = [j for j in summary["jobs"] if j["name"].endswith("lag-1")]
    assert len(matches) == 3 and all(j["status"] == "complete" for j in matches)
    for job in matches:
        detail = json.loads(Path(job["path"]).read_text())
        expected_temperature = 1.0 if job["name"] == "policy-lag-1" else 0.0
        for contestant in ("control", "variant"):
            assert (
                detail["result"]["settings"][contestant]["temperature"]
                == expected_temperature
            )
        assert (
            detail["control"]["sha256"]
            == validation_lineage.reference(first.checkpoint.path, 1)["sha256"]
        )
    assert any(j["status"] == "skipped" for j in summary["jobs"])
    assert json.loads((child.path / "status.json").read_text())["status"] == "complete"
    initial = json.loads(
        (first.path / "metrics/validation/000001/summary.json").read_text()
    )
    assert not any(j["name"].startswith("policy-greedy") for j in initial["jobs"])


def test_failed_validation_preserves_saved_training_and_rng(tmp_path, monkeypatch):
    plain = launch(tmp_path / "plain", config(False))

    def fail(*args, **kwargs):
        np.random.random(10)
        torch.rand(10)
        raise RuntimeError("evaluation failed deliberately")

    monkeypatch.setattr(evaluation, "evaluate_checkpoints", fail)
    monitored = launch(tmp_path / "monitored", config())
    assert_learning_equal(load_result(plain), load_result(monitored))
    final = json.loads((monitored.path / "status.json").read_text())
    assert final["validation"]["status"] == "degraded"
    assert monitored.checkpoint.path.is_file()
    assert load_result(monitored)["progress"]["iteration"] == 2


def test_completed_cache_reused_but_interrupted_and_changed_protocol_rerun(
    tmp_path, monkeypatch
):
    result = launch(tmp_path / "source", config(iterations=1))
    payload = load_result(result)
    from skyjo.experiments.state import TrainingState
    from skyjo.search.configuration import SearchConfig

    settings = RoutineValidationConfig(enabled=True, games=2, workers=1, tactical=False)
    state = TrainingState(
        checkpoint.TrainingProgress(**payload["progress"]),
        validation_lineage=tuple(payload["continuation_state"]["validation_lineage"]),
    )
    candidate = validation_lineage.reference(result.checkpoint.path, 1)
    validator = training_validation.RoutineValidator(
        settings, tmp_path / "validation", SearchConfig()
    )
    first = validator.evaluate(state, candidate)
    original = evaluation.evaluate_checkpoints
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluation, "evaluate_checkpoints", counted)
    second = validator.evaluate(state, candidate)
    assert not calls and all(
        j.get("reused") for j in second["jobs"] if j["status"] == "complete"
    )
    path = Path(first["jobs"][0]["path"])
    interrupted = json.loads(path.read_text())
    interrupted["status"] = "running"
    path.write_text(json.dumps(interrupted))
    validator.evaluate(state, candidate)
    assert len(calls) == 1
    changed = training_validation.RoutineValidator(
        RoutineValidationConfig(
            enabled=True, games=2, workers=1, tactical=False, policy_temperature=0.25
        ),
        tmp_path / "validation",
        SearchConfig(),
    )
    changed.evaluate(state, candidate)
    assert len(calls) == 3


def test_monitoring_config_paths_inherit_at_declaration_and_missing_panels_fail_preflight(
    tmp_path,
):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.toml").write_text(
        '[validation.routine]\nenabled = true\nordinary_panel = "missing"\n'
    )
    child = tmp_path / "child.toml"
    child.write_text('extends = "base/config.toml"\n')
    source, _ = experiment_config.configuration_sources(child)
    assert source["validation"]["routine"]["ordinary_panel"] == str(base / "missing")
    with pytest.raises(FileNotFoundError):
        experiment_config.load_configuration(child)
    with pytest.raises(ValueError, match="seat pairs"):
        RoutineValidationConfig(games=3)
    with pytest.raises(ValueError, match="temperature"):
        RoutineValidationConfig(policy_temperature=float("nan"))
    with pytest.raises(ValueError, match="interval"):
        RoutineValidationConfig(greedy_policy_interval=-1)
