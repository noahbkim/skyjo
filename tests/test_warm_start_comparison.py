import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_warm_start_comparison as cli
from skyjo.experiments import runs
from skyjo.experiments import warm_start_comparison as panel
from skyjo.simulation.jobs import derive_game_seed


def _stage(root: Path, *, inherited_games: int, prefit: int) -> Path:
    run = root / "completed"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"status": "completed"}))
    failed = root / "failed"
    failed.mkdir()
    (failed / "run.json").write_text(json.dumps({"status": "failed"}))
    artifacts, events = [], []
    for index, role in enumerate(("initial", "final")):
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
                    "generated_games": inherited_games + 2 * index,
                    "optimizer_steps": prefit + 8 * index,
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
                "context": {"optimizer_steps": prefit, "seconds": 10},
            }
        )
    for name, records in (("artifacts", artifacts), ("trajectory", events)):
        (run / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records)
        )
    return root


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
    calls = []

    def match(settings):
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
