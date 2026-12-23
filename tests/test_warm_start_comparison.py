import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import run_warm_start_comparison as cli
from skyjo.experiments import runs
from skyjo.experiments import warm_start_comparison as panel
from skyjo.simulation.jobs import derive_game_seed


def _stage(
    root: Path,
    *,
    inherited_games: int,
    prefit: int,
    start_iteration: int = 0,
    prefit_checkpoints=(),
) -> Path:
    run = root / "completed"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"status": "completed"}))
    failed = root / "failed"
    failed.mkdir()
    (failed / "run.json").write_text(json.dumps({"status": "failed"}))
    artifacts, events = [], []
    for index, role in enumerate(("initial", "periodic", "final")):
        path = run / f"{index}.pth"
        path.write_text(f"{root.name}-{index}")
        artifacts.append(
            {
                "kind": "registered",
                "artifact_kind": "checkpoint",
                "metadata": {"role": role},
                "artifact_id": str(index),
                "path": path.name,
                "sha256": runs.file_digest(path),
                "progress": {
                    "iteration": start_iteration + index,
                    "generated_games": inherited_games + 2 * index,
                    "optimizer_steps": prefit + 8 * index,
                    "sampled_positions": (prefit + 8 * index) * 4,
                    "generated_positions": 5 + 100 * index,
                },
            }
        )
        events.append(
            {
                "kind": "checkpoint_saved",
                "context": {"artifact_id": str(index)},
                "progress": {"elapsed_seconds": 12 + 5 * index},
            }
        )
    if prefit:
        events.append(
            {
                "kind": "replay_prefit_completed",
                "context": {
                    "optimizer_steps": prefit,
                    "source_positions": 128,
                    "seconds": 10,
                },
            }
        )
    for step in prefit_checkpoints:
        path = run / f"prefit_{step:06d}.pth"
        path.write_text(f"student-prefit-{step}")
        artifacts.append(
            {
                "kind": "registered",
                "artifact_kind": "prefit_checkpoint",
                "metadata": {"role": "prefit"},
                "artifact_id": f"prefit-{step}",
                "path": path.name,
                "sha256": runs.file_digest(path),
                "progress": {
                    "iteration": 0,
                    "generated_games": 0,
                    "optimizer_steps": step,
                    "sampled_positions": step * 4,
                },
            }
        )
        events.append(
            {
                "kind": "checkpoint_saved",
                "context": {"artifact_id": f"prefit-{step}"},
                "progress": {"elapsed_seconds": 5},
            }
        )
    for name, records in (("artifacts", artifacts), ("trajectory", events)):
        (run / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
    return root


def _record_matches(monkeypatch, student, parent):
    calls = []

    def match(settings, *, capture_dir):
        assert capture_dir.name.endswith("-replay")
        calls.append(settings)
        assert settings.variant.iterations == settings.control.iterations == 512
        assert (
            settings.variant.temperature
            == settings.control.search.dirichlet_epsilon
            == 0
        )
        later_student_vs_parent = (
            Path(settings.variant.checkpoint) == student / "completed/1.pth"
            and Path(settings.control.checkpoint) == parent
        )
        records = [
            {
                "seed_index": index,
                "seed": derive_game_seed(settings.seed, index, 0x4556414C),
                "seats": seats,
                "variant_win_credit": 1 if later_student_vs_parent else seat,
            }
            for index in range(2)
            for seat, seats in enumerate(
                (["variant", "control"], ["control", "variant"])
            )
        ]
        return SimpleNamespace(
            to_dict=lambda: {
                "games": records,
                "variant_win_fraction": 1.0 if later_student_vs_parent else 0.5,
                "checkpoints": {
                    role: {
                        "sha256": runs.file_digest(
                            Path(getattr(settings, role).checkpoint)
                        )
                    }
                    for role in ("control", "variant")
                },
            }
        )

    monkeypatch.setattr(panel.evaluation, "evaluate_checkpoints", match)
    return calls


def test_matched_game_counts_prefit_cost_and_reuse_when_control_added(
    tmp_path, monkeypatch
):
    student = _stage(tmp_path / "student", inherited_games=0, prefit=64)
    control = _stage(tmp_path / "control", inherited_games=77_824, prefit=0)
    parent = tmp_path / "parent.pth"
    parent.write_text("cp37")
    monkeypatch.setattr(
        panel,
        "decode_checkpoint",
        lambda _: {
            "progress": {"generated_games": 75_776},
            "configuration": {
                "player": {"search": {"c_puct": 1, "dirichlet_epsilon": 0.25}}
            },
        },
    )
    calls = _record_matches(monkeypatch, student, parent)
    kwargs = {
        "student_run": student,
        "parent": parent,
        "added_games": [0, 2],
        "output": tmp_path / "reports",
        "seed_count": 2,
        "backend": "reference",
    }
    assert len(cli.compare(**kwargs)) == len(calls) == 2
    paths = cli.compare(control_run=control, **kwargs)
    assert len(paths) == len(calls) == 6
    activity = (kwargs["output"] / "activity.log").read_text()
    assert activity.count("win credit") == 6
    assert "95% CI" in activity
    summary = (tmp_path / "reports/paired-trajectory.md").read_text()
    assert "| 2 | 50.0 [50.0, 50.0] | 0.0 [0.0, 0.0] | 50.0 [50.0, 50.0] |" in summary
    assert (tmp_path / "reports/student-trajectory.md").is_file()
    matched = json.loads(
        (tmp_path / "reports/00000002-student-vs-control.json").read_text()
    )
    assert matched["win_credit_ci95"] == [0.5, 0.5]
    assert matched["protocol"]["variant"]["progress"]["generated_games"] == 2
    assert matched["protocol"]["control"]["progress"]["generated_games"] == 77_826
    assert matched["protocol"]["variant"]["prefit"]["optimizer_steps"] == 64
    assert matched["protocol"]["variant"]["online_optimizer_steps"] == 8
    with pytest.raises(ValueError, match="different inputs or settings"):
        cli.compare(**kwargs, seed=10)
    with pytest.raises(ValueError, match="Missing checkpoint"):
        cli.compare(**(kwargs | {"added_games": [1]}))
    assert len(calls) == 6


@pytest.mark.parametrize("first_recorded_cp", [25, 26])
def test_historical_origin_and_alias_use_one_measured_zero_match(
    tmp_path, monkeypatch, first_recorded_cp
):
    student = _stage(
        tmp_path / "student", inherited_games=0, prefit=64, prefit_checkpoints=[32]
    )
    history = _stage(
        tmp_path / "history",
        inherited_games=2 * first_recorded_cp,
        start_iteration=first_recorded_cp,
        prefit=0,
    )
    parent = tmp_path / "original26.pth"
    parent.write_text("original serialized parent")
    anchor_weight = 1

    def decode(path):
        return {
            "progress": {"iteration": 26, "generated_games": 52},
            "configuration": {"player": {"search": {}}},
            "model_state_dict": {
                "w": torch.tensor([anchor_weight if path == parent else 1])
            },
        }

    monkeypatch.setattr(panel, "decode_checkpoint", decode)
    calls = _record_matches(monkeypatch, student, parent)
    output = tmp_path / "comparisons"
    kwargs = {
        "student_run": student,
        "control_run": history,
        "parent": parent,
        "added_games": [0, 2],
        "output": output,
        "historical_start_iteration": 26,
        "backend": "reference",
        "seed_count": 2,
    }
    assert len(cli.compare(**kwargs)) == len(calls) == 6
    assert (f"{calls[0].variant.checkpoint}", f"{calls[0].control.checkpoint}") == (
        str(student / "completed/prefit_000032.pth"),
        str(parent),
    )
    assert (f"{calls[-1].variant.checkpoint}", f"{calls[-1].control.checkpoint}") == (
        str(student / "completed/1.pth"),
        str(student / "completed/0.pth"),
    )
    summary = (output / "historical-trajectory.md").read_text()
    assert "| 32 | 1.000 |" in summary
    assert "| 64 | 2.000 |" in summary
    assert "Student vs previous evaluated student (%)" in summary
    assert "| 0 | 0 | 26 | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0]" in summary
    assert "| 2 | 1 | 27 |" in summary
    control = json.loads((output / "00000002-student-vs-control.json").read_text())[
        "protocol"
    ]["control"]
    assert (
        control["branch_elapsed_seconds"],
        control["online_optimizer_steps"],
        control["online_generated_positions"],
    ) == (5, 8, 100)
    assert control["progress"]["iteration"] == 27
    assert control["progress"]["generated_games"] == 54
    assert len(panel.compare_milestones(**kwargs, prefit_steps=[32])) == len(calls) == 6
    with pytest.raises(ValueError, match="Missing prefit checkpoint"):
        panel.compare_milestones(**kwargs, prefit_steps=[16, 32])
    anchor_weight = 2
    with pytest.raises(ValueError, match="historical starting checkpoint"):
        cli.compare(**kwargs)
    assert len(calls) == 6


def test_adding_online_milestone_preserves_the_original_direct_student_match(
    tmp_path, monkeypatch
):
    student = _stage(tmp_path / "student", inherited_games=0, prefit=64)
    history = _stage(
        tmp_path / "history", inherited_games=52, prefit=0, start_iteration=26
    )
    parent = history / "completed/0.pth"
    monkeypatch.setattr(
        panel,
        "decode_checkpoint",
        lambda _: {
            "progress": {"iteration": 26},
            "configuration": {"player": {"search": {}}},
        },
    )
    calls = _record_matches(monkeypatch, student, parent)
    output = tmp_path / "comparisons"
    kwargs = {
        "student_run": student,
        "control_run": history,
        "parent": parent,
        "output": output,
        "historical_start_iteration": 26,
        "backend": "reference",
        "seed_count": 2,
    }
    panel.compare_milestones(**kwargs, added_games=[0, 4])
    assert len(calls) == 5
    panel.compare_milestones(**kwargs, added_games=[0, 2, 4])
    assert len(calls) == 10
    for previous, expected in [(0, "0.pth"), (2, "1.pth")]:
        path = output / f"00000004-student-vs-student-at-{previous:08d}.json"
        assert json.loads(path.read_text())["protocol"]["control"]["path"] == str(
            student / "completed" / expected
        )
