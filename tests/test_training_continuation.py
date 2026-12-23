"""Continuation state and completed-iteration budget boundaries."""

import copy
import json
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from helpers import NaiveQuickFinishPlayer

from skyjo.experiments import experiment_config, runs, training_budget, training_setup
from skyjo.experiments import selfplay_training as runner
from skyjo.experiments import suites as experiments
from skyjo.learning import buffer, continuation, models, replay_io, targets
from skyjo.learning.learner import Learner
from skyjo.learning.train import CosineLearningRate
from skyjo.simulation import play

ROOT = Path(__file__).resolve().parents[1]


def records(path, name):
    return [json.loads(line) for line in (path / name).read_text().splitlines()]


def final_checkpoint(path):
    artifact = next(
        a
        for a in reversed(records(path, "artifacts.jsonl"))
        if a.get("artifact_kind") == "checkpoint" and a["metadata"]["role"] == "final"
    )
    file = path / artifact["path"]
    return file, torch.load(file, weights_only=False)


def smoke_config():
    config = experiment_config.load_configuration(ROOT / "configs/smoke.toml")[1]
    config.pop("derived", None)
    config["selfplay"]["games_per_iteration"] = 1
    return config


def launch(tmp_path, config):
    file = tmp_path / "input.json"
    file.write_text(json.dumps(config))
    return runner.launch(
        file, tmp_path / "runs", repository=ROOT, allow_dirty=True
    ).path


@pytest.fixture(scope="module")
def parent_run(tmp_path_factory):
    return launch(tmp_path_factory.mktemp("parent"), smoke_config())


def child_config(parent):
    config = smoke_config()
    config["initial_checkpoint"] = str(final_checkpoint(parent)[0])
    config["replay"]["initial_dataset"] = str(parent / "data/replay")
    return config


@pytest.mark.parametrize(
    "limits", [(0, 0), (-1, 1), (1.5, 0), (1, -1), (1, float("inf")), (1, float("nan"))]
)
def test_invalid_budgets(limits, tmp_path):
    with pytest.raises(ValueError):
        experiment_config.resolve_configuration(
            {"budget": dict(zip(("iterations", "max_seconds"), limits))},
            base_directory=tmp_path,
        )


def test_budget_counts_invocation_time_and_either_cap(monkeypatch):
    clock = SimpleNamespace(perf_counter=lambda: 109.0)
    monkeypatch.setattr(training_budget, "time", clock)
    budget = training_budget.TrainingBudget(2, 10, started=100)
    assert budget.stop_reason(1) is None
    assert budget.stop_reason(2) == "iteration_limit"
    clock.perf_counter = lambda: 112.0
    assert budget.stop_reason(1) == "time_limit"
    assert budget.stop_reason(2) == "both"
    assert budget.metrics()["time/budget_overshoot_seconds"] == 2


@pytest.mark.parametrize(
    "stage",
    ["setup", "worker_setup", "generation", "training", "validation", "recording"],
)
def test_deadline_finishes_iteration_and_forces_final_save(
    tmp_path, monkeypatch, stage
):
    config = smoke_config()
    config["budget"].update(iterations=0, max_seconds=10, checkpoint_interval=99)
    config["validation"]["concept_interval"] = 1
    elapsed = [0.0]
    monkeypatch.setattr(
        training_budget.TrainingBudget, "elapsed", lambda self: elapsed[0]
    )
    sample = play.play_game(
        [NaiveQuickFinishPlayer(), NaiveQuickFinishPlayer()],
        environment_rng=np.random.default_rng(1),
        action_rng=np.random.default_rng(2),
    )
    calls = []

    def generate(pool, **kwargs):
        calls.append(kwargs["first_game_index"])
        if stage == "generation":
            elapsed[0] = 12
        return [runner.GeneratedGame(kwargs["first_game_index"], 3, sample)]

    def pool(**kwargs):
        if stage == "worker_setup":
            elapsed[0] = 12
        return nullcontext(None)

    monkeypatch.setattr(runner, "generate_iteration", generate)
    monkeypatch.setattr(runner.mp, "Pool", pool)
    target, name = {
        "setup": (models, "build"),
        "training": (runner.train, "train_iteration"),
        "validation": (runner.explain, "evaluate_concepts"),
        "recording": (runner.experiment_training.RecipeRecording, "save_rounds"),
    }.get(stage, (None, None))
    if target is not None:
        original = getattr(target, name)
        count = 0

        def expire(*args, **kwargs):
            nonlocal count
            result = original(*args, **kwargs)
            count += 1
            if stage != "validation" or count == 2:
                elapsed[0] = 12
            return result

        monkeypatch.setattr(target, name, expire)
    path = launch(tmp_path, config)
    expected = 0 if stage in ("setup", "worker_setup") else 1
    assert len(calls) == expected
    _, payload = final_checkpoint(path)
    assert payload["progress"]["iteration"] == expected
    assert (payload["progress"]["optimizer_steps"] > 0) == bool(expected)
    trace = records(path, "trajectory.jsonl")
    finish = next(e for e in trace if e["kind"] == "budget_completed")
    assert finish["context"]["stop_reason"] == "time_limit"
    assert finish["metrics"]["time/budget_overshoot_seconds"] == 2
    assert json.loads((path / "run.json").read_text())["status"] == "completed"
    if expected:
        assert any(e["kind"] == "iteration_completed" for e in trace)
        assert (path / "data/replay/manifest.json").is_file()
    concepts = [
        e["progress"]["iteration"] for e in trace if e["kind"] == "concept_checks"
    ]
    assert concepts == ([0, 1] if expected else [0])


def test_continuations_restore_exact_state_and_reproduce_updates(
    parent_run, tmp_path, monkeypatch
):
    source, parent = final_checkpoint(parent_run)
    protected = [source, *sorted((parent_run / "data/replay").rglob("*"))]
    digests = {p: runs.file_digest(p) for p in protected if p.is_file()}
    config = child_config(parent_run)
    children = [launch(tmp_path, config), launch(tmp_path, config)]
    for child in children:
        entries = records(child, "artifacts.jsonl")
        initial = next(a for a in entries if a.get("artifact_kind") == "checkpoint")
        start = torch.load(child / initial["path"], weights_only=False)
        torch.testing.assert_close(
            start["model_state_dict"], parent["model_state_dict"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            start["optimizer_state_dict"],
            parent["optimizer_state_dict"],
            rtol=0,
            atol=0,
        )
        assert start["rng_state"]["python"] == parent["rng_state"]["python"]
        np.testing.assert_equal(
            start["rng_state"]["numpy"], parent["rng_state"]["numpy"]
        )
        assert torch.equal(
            start["rng_state"]["torch_cpu"], parent["rng_state"]["torch_cpu"]
        )
        _, final = final_checkpoint(child)
        assert final["progress"]["iteration"] == 2
        assert final["progress"]["generated_games"] == 2
        assert final["continuation_state"]["next_game_index"] == 2
        trace = records(child, "trajectory.jsonl")
        lineage = next(
            e["context"] for e in trace if e["kind"] == "continuation_started"
        )
        assert lineage["checkpoint_sha256"] == digests[source]
        assert lineage["run_id"] == parent_run.name
        assert (
            lineage["source_replay_dataset_id"]
            == json.loads((parent_run / "data/replay/manifest.json").read_text())[
                "dataset_id"
            ]
        )
        assert trace[-1]["progress"]["additional_iterations"] == 1
        rounds = [a for a in entries if a.get("artifact_kind") == "round_statistics"]
        assert {r["game_index"] for a in rounds for r in records(child, a["path"])} == {
            1
        }
    first, second = [final_checkpoint(p)[1] for p in children]
    torch.testing.assert_close(
        first["model_state_dict"], second["model_state_dict"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        first["optimizer_state_dict"], second["optimizer_state_dict"], rtol=0, atol=0
    )
    assert {p: runs.file_digest(p) for p in digests} == digests

    # Continuing also matches the second update of an uninterrupted run.
    uninterrupted = smoke_config()
    uninterrupted["budget"]["iterations"] = 2
    _, result = final_checkpoint(launch(tmp_path, uninterrupted))
    torch.testing.assert_close(
        first["model_state_dict"], result["model_state_dict"], rtol=0, atol=0
    )


def test_replay_ratio_switches_after_fill_and_survives_continuation(
    tmp_path, monkeypatch
):
    sample = play.play_game(
        [NaiveQuickFinishPlayer(), NaiveQuickFinishPlayer()],
        environment_rng=np.random.default_rng(1),
        action_rng=np.random.default_rng(2),
    )
    positions = len(targets.build_training_batch(sample))
    monkeypatch.setattr(runner.mp, "Pool", lambda **kwargs: nullcontext(None))
    monkeypatch.setattr(
        runner,
        "generate_iteration",
        lambda pool, **kwargs: [
            runner.GeneratedGame(kwargs["first_game_index"], 3, sample)
        ],
    )
    config = smoke_config()
    config["validation"]["concept_interval"] = 0
    config["training"].update(
        batch_size=positions, replay_ratio=1.0, replay_ratio_after_fill=2.0
    )
    config["replay"]["capacity"] = 2 * positions + 1
    config["budget"]["iterations"] = 3
    parent = launch(tmp_path, config)
    trace = records(parent, "trajectory.jsonl")
    assert [
        e["metrics"]["training/optimizer_steps"]
        for e in trace
        if e["kind"] == "training"
    ] == [1, 1, 1]
    changes = [e for e in trace if e["kind"] == "replay_ratio_changed"]
    assert len(changes) == 1
    assert changes[0]["context"]["applies_from_iteration"] == 4

    child = copy.deepcopy(config)
    child["budget"]["iterations"] = 1
    child["initial_checkpoint"] = str(final_checkpoint(parent)[0])
    child["replay"]["initial_dataset"] = str(parent / "data/replay")
    continued = launch(tmp_path, child)
    assert (
        next(
            e["metrics"]["training/optimizer_steps"]
            for e in records(continued, "trajectory.jsonl")
            if e["kind"] == "training"
        )
        == 2
    )

    # An uninterrupted run and a restored run must perform the same updates.
    config["budget"]["iterations"] = 4
    uninterrupted = launch(tmp_path, config)
    torch.testing.assert_close(
        final_checkpoint(continued)[1]["model_state_dict"],
        final_checkpoint(uninterrupted)[1]["model_state_dict"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        final_checkpoint(continued)[1]["optimizer_state_dict"],
        final_checkpoint(uninterrupted)[1]["optimizer_state_dict"],
        rtol=0,
        atol=0,
    )

    # Enlarging replay again starts a new filling phase, not inherited ratio2.
    child["replay"]["capacity"] = 4 * positions + 1
    expanded = launch(tmp_path, child)
    assert (
        next(
            e["metrics"]["training/optimizer_steps"]
            for e in records(expanded, "trajectory.jsonl")
            if e["kind"] == "training"
        )
        == 1
    )


@pytest.mark.parametrize("ratio", [0, "8", True])
def test_invalid_replay_ratio_after_fill_fails_during_resolution(tmp_path, ratio):
    with pytest.raises(ValueError, match="replay_ratio_after_fill"):
        experiment_config.resolve_configuration(
            {"training": {"replay_ratio_after_fill": ratio}}, base_directory=tmp_path
        )


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("seed", 5, "seed"),
        ("players", 3, "player count"),
        ("auxiliary_objectives", {"round_raw_score": 0.1}, "heads"),
    ],
)
def test_continuation_rejects_incompatible_learning_contract(
    parent_run, tmp_path, key, value, message
):
    config = experiment_config.resolve_configuration(
        child_config(parent_run), base_directory=tmp_path
    )
    config[key] = value
    with pytest.raises(ValueError, match=message):
        continuation.load(final_checkpoint(parent_run)[0], config)


def test_replay_copy_preserves_order_and_requires_expected_identity(
    parent_run, tmp_path, monkeypatch
):
    source = parent_run / "data/replay"
    replay = replay_io.load(source)
    config = buffer.Config(
        max_size=len(replay),
        spatial_input_shape=replay.spatial_input_buffer.shape[1:],
        non_spatial_input_shape=replay.non_spatial_input_buffer.shape[1:],
        action_mask_shape=replay.action_masks.shape[1:],
        target_specs=replay.target_specs,
    )
    copied = training_setup.initialize_training_data_buffer(
        config, source, replay.dataset_id
    )
    assert copied.spatial_input_buffer.flags.writeable
    np.testing.assert_equal(
        copied.ordered_batch().spatial_inputs, replay.ordered_batch().spatial_inputs
    )
    assert copied.game_indices == replay.game_indices
    with pytest.raises(ValueError, match="identity"):
        training_setup.initialize_training_data_buffer(config, source, "different")


def test_wider_student_fits_teacher_replay_before_generating(parent_run, tmp_path):
    source = parent_run / "data/replay"
    original = {p: runs.file_digest(p) for p in source.rglob("*") if p.is_file()}
    config = smoke_config()
    config["model"].update(
        embedding_dimensions=16, global_state_embedding_dimensions=32
    )
    config["replay"]["initial_dataset"] = str(source)
    config["training"].update(
        prefit_steps=3,
        prefit_checkpoint_steps=[1, 2],
        batch_size=8,
        learn_rate_final=0.0001,
        gradient_diagnostic=True,
    )
    path = launch(tmp_path, config)

    initial = torch.load(path / "checkpoints/checkpoint_000000.pth", weights_only=False)
    replay = replay_io.load(source)
    expected = Learner.from_configuration(config, config["seed"])
    schedule = CosineLearningRate(config["training"]["learn_rate"], 0.0001)
    expected.fit(replay, steps=3, batch_size=8, learning_rate_schedule=schedule)
    torch.testing.assert_close(
        initial["model_state_dict"], expected.model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        initial["optimizer_state_dict"], expected.optimizer.state_dict(), rtol=0, atol=0
    )
    assert torch.equal(initial["rng_state"]["torch_cpu"], torch.get_rng_state())
    assert initial["sampling_rng_state"] == expected.sampling_rng.bit_generator.state
    assert (
        initial["progress"]["generated_games"]
        == initial["continuation_state"]["generated_positions"]
        == 0
    )
    assert initial["progress"]["optimizer_steps"] == 3
    assert initial["progress"]["sampled_positions"] == 24
    snapshots = [
        record
        for record in records(path, "artifacts.jsonl")
        if record.get("artifact_kind") == "prefit_checkpoint"
    ]
    assert [record["progress"]["optimizer_steps"] for record in snapshots] == [1, 2]
    for step, record in enumerate(snapshots, start=1):
        assert record["metadata"]["role"] == "prefit"
        assert record["path"] == f"checkpoints/prefit_{step:06d}.pth"
        assert runs.file_digest(path / record["path"]) == record["sha256"]
        partial = torch.load(path / record["path"], weights_only=False)
        assert partial["progress"]["sampled_positions"] == step * 8
        assert partial["progress"]["generated_games"] == 0
        assert partial["optimizer_state_dict"]["param_groups"][0][
            "lr"
        ] == schedule.at_step(step - 1, 3)
    prefit = initial["configuration"]["replay_prefit"]
    assert prefit["source_dataset_id"] == replay.dataset_id
    result = json.loads((path / "result.json").read_text())
    assert result["timings"]["time/prefit_seconds"] == prefit["seconds"] > 0
    (diagnostic,) = [
        e for e in records(path, "trajectory.jsonl") if e["kind"] == "gradient_scales"
    ]
    assert diagnostic["context"]["phase"] == "replay_prefit"

    output_replay = replay_io.load(path / "data/replay")
    assert output_replay.game_indices == (
        *replay.game_indices,
        max(replay.game_indices) + 1,
    )
    generation = output_replay.dataset_metadata["generation_metadata"][
        "latest_generated_batch"
    ]
    assert Path(generation["checkpoint_path"]).samefile(
        path / "checkpoints/checkpoint_000000.pth"
    )
    _, final = final_checkpoint(path)
    assert final["progress"]["generated_games"] == 1
    assert final["progress"]["optimizer_steps"] > 3
    assert {p: runs.file_digest(p) for p in original} == original


def test_replay_prefit_cannot_repeat_on_continuation(parent_run, tmp_path):
    config = child_config(parent_run)
    config["training"]["prefit_steps"] = 1
    with pytest.raises(ValueError, match="fresh model"):
        experiment_config.resolve_configuration(config, base_directory=tmp_path)


def test_checkpoint_path_inheritance_and_required_replay(parent_run, tmp_path):
    config = child_config(parent_run)
    expected = config["initial_checkpoint"]
    config["initial_checkpoint"] = os.path.relpath(expected, tmp_path)
    file = tmp_path / "base.json"
    file.write_text(json.dumps(config))
    child_dir = tmp_path / "nested"
    child_dir.mkdir()
    child = child_dir / "child.toml"
    child.write_text(
        'extends = "../base.json"\n[budget]\niterations = 0\nmax_seconds = 10\n'
    )
    resolved = experiment_config.load_configuration(child)[1]
    assert resolved["initial_checkpoint"] == expected
    config["replay"]["initial_dataset"] = None
    with pytest.raises(ValueError, match="requires replay"):
        experiment_config.resolve_configuration(config, base_directory=tmp_path)


def test_existing_suite_accepts_setup_timeout_final_checkpoint(tmp_path):
    suite = tmp_path / "suite.toml"
    suite.write_text(f'''name = "zero-work-budget-smoke"
baseline = "{ROOT / "configs/smoke.toml"}"
seeds = [0]
[variants.control.budget]
iterations = 0
max_seconds = 0.000000001
''')
    path = experiments.launch_suite(
        suite, tmp_path / "runs", repository=ROOT, allow_dirty=True
    )
    report = json.loads((path / "comparison.json").read_text())
    (child,) = report["runs"]
    assert child["progress"]["iteration"] == 0
    assert Path(child["checkpoint"]["absolute_path"]).is_file()
    assert child["timings"]["time/run_seconds"] > 0


def test_auxiliary_selfplay_continuation_preserves_enabled_heads(tmp_path):
    configuration = smoke_config()
    configuration["auxiliary_objectives"] = {"round_raw_score": 0.1}
    parent_path = launch(tmp_path, configuration)
    source, parent = final_checkpoint(parent_path)
    assert parent["configuration"]["auxiliary_objectives"] == {"round_raw_score": 0.1}
    configuration["initial_checkpoint"] = str(source)
    configuration["replay"]["initial_dataset"] = str(parent_path / "data/replay")
    child_path = launch(tmp_path, configuration)
    _, child = final_checkpoint(child_path)
    assert child["progress"]["optimizer_steps"] > parent["progress"]["optimizer_steps"]
    assert child["model_state_dict"].keys() == parent["model_state_dict"].keys()
    assert any(
        name.startswith("auxiliary_heads.round_raw_score")
        for name in child["model_state_dict"]
    )
