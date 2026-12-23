import json
import os

import pytest
from typer.testing import CliRunner

import report_experiments
from skyjo import cli
from skyjo.analytics.experiment_status import collect_status


def test_discovery_uses_controller_receipt_and_limits_before_reading(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    old_receipt = old / "status.json"
    old_receipt.write_text("unfinished JSON")
    os.utime(old_receipt, (1, 1))
    current = tmp_path / "current"
    current.mkdir()
    source = current / "status.json"
    source.write_text(
        json.dumps(
            {
                "state": "running",
                "job": "generate",
                "updated": "2026-12-07T10:00:00Z",
                "progress": {
                    "completed_selfplay_games": 0,
                    "planned_selfplay_games": 200,
                },
            }
        )
    )
    queue = current / "queue-status.json"
    queue.write_text('{"status":"launched"}')
    nested = current / "smoke"
    nested.mkdir()
    (nested / "status.json").write_text('{"state":"complete"}')

    [row] = collect_status(root=tmp_path, limit=1)
    assert row["source"] == str(source)
    assert row["state"] == "running" and row["phase"] == "generate"
    assert row["updated"] == "2026-12-07T10:00:00Z"
    assert row["progress"] == {
        "completed_selfplay_games": 0,
        "planned_selfplay_games": 200,
    }
    assert collect_status([queue])[0]["state"] == "launched"


def test_explicit_runs_preserve_order_and_published_accounting(tmp_path):
    run = tmp_path / "fit"
    run.mkdir()
    (run / "run.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "created_at": "2026-12-06",
                "finished_at": "2026-12-07",
                "error": {"message": "out of space"},
                "final_progress": {"optimizer_steps": 81},
            }
        )
    )
    panel = tmp_path / "panel"
    panel.mkdir()
    (panel / "status.json").write_text(
        json.dumps(
            {
                "complete": True,
                "completed": ["fit", "play"],
                "games_completed": 8,
                "games_planned": 16,
            }
        )
    )
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "queue-status.json").write_text('{"status":"waiting"}')

    first, second, third = collect_status([panel, run, queue], limit=1)
    assert first["state"] == "complete" and first["updated"] is None
    assert first["progress"] == {
        "completed_count": 2,
        "games_completed": 8,
        "games_planned": 16,
    }
    assert (second["state"], second["detail"], second["updated"]) == (
        "failed",
        "out of space",
        "2026-12-07",
    )
    assert second["progress"] == {"optimizer_steps": 81}
    assert third["state"] == "waiting" and third["source"].endswith(
        "/queue-status.json"
    )


def test_missing_and_invalid_receipts_identify_the_source(tmp_path):
    with pytest.raises(ValueError, match=str(tmp_path)):
        collect_status([tmp_path])
    source = tmp_path / "status.json"
    source.write_text("{")
    with pytest.raises(ValueError, match=str(source)):
        collect_status([tmp_path])


def test_reporting_does_not_need_a_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "site-packages/skyjo/cli.py"))
    (tmp_path / "status.json").write_text('{"state":"running"}')
    runner = CliRunner()
    for app in (cli.app, report_experiments.app):
        result = runner.invoke(app, ["status", str(tmp_path), "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == collect_status([tmp_path])
    for args in (
        ["train", "--config", "recipe.toml"],
        ["compare", "--control", "a.pth"],
    ):
        result = runner.invoke(cli.app, args)
        assert result.exit_code == 2
        assert "Git checkout" in result.output
