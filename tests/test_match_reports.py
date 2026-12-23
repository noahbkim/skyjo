import json

import pytest
from typer.testing import CliRunner

import report_experiments
from skyjo import cli
from skyjo.analytics.match_reports import summarize_reports


def block(tmp_path, name, deal, **updates):
    actors = {
        "control": {"path": "control", "sha256": "a" * 64},
        "variant": {"path": "variant", "sha256": "b" * 64},
    }
    games = [
        {
            "seed": deal,
            "seats": seats,
            "variant_win_credit": 1.0 if seats[0] == "variant" else 0.0,
            "control_minus_variant": 10 if seats[0] == "variant" else -10,
            "cumulative_scores": [90, 100],
        }
        for seats in (["control", "variant"], ["variant", "control"])
    ]
    settings = {
        role: {
            "mode": "search",
            "iterations": 512,
            "temperature": 0.0,
            "search": {"dirichlet_epsilon": 0},
            "checkpoint": role,
        }
        for role in actors
    }
    payload = {
        "settings": dict(settings, seed=deal, seed_count=1, first_round=False),
        "checkpoints": actors,
        "games": games,
        **updates,
    }
    path = tmp_path / name
    path.write_text(json.dumps(payload))
    return path


def test_separate_seeds_and_seed_indices_pool_by_ordered_checkpoint_hash(tmp_path):
    left = block(tmp_path, "a.json", 102)
    right = block(tmp_path, "b.json", 981)
    result = json.loads(right.read_text())
    result["settings"]["workers"] = 7
    result["checkpoints"]["control"]["path"] = "/copy/control"
    result["settings"]["control"]["checkpoint"] = "/copy/control"
    right.write_text(json.dumps(result))
    summary = summarize_reports([left, right], seed=42)
    assert (summary["pairs"], summary["game_count"], summary["reports"]) == (2, 4, 2)
    assert summary["variant_win_fraction"] == 0.5
    assert summary["first_round"] is False
    assert summary["checkpoints"]["control"] == {"path": "control", "sha256": "a" * 64}
    with pytest.raises(ValueError, match="overlapping deal"):
        summarize_reports([left, left])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda r: r["settings"]["variant"].update(iterations=32),
            "settings differ",
        ),
        (
            lambda r: r["checkpoints"].update(variant=r["checkpoints"]["control"]),
            "identities",
        ),
        (lambda r: r.pop("settings"), "pooling requires"),
        (lambda r: r["settings"].update(first_round=True), "settings differ"),
        (lambda r: r["settings"].update(seed_count=4), "declared number"),
    ],
)
def test_incompatible_or_incomplete_block_rejected(tmp_path, change, message):
    left = block(tmp_path, "a.json", 1)
    right = block(tmp_path, "b.json", 2)
    second = json.loads(right.read_text())
    change(second)
    right.write_text(json.dumps(second))
    with pytest.raises(ValueError, match=message):
        summarize_reports([left, right])


def test_registered_arena_blocks_are_bound_even_without_inline_search_settings(
    tmp_path,
):
    paths = [block(tmp_path, f"block-{i}.json", i) for i in (1, 2)]
    for path in paths:
        report = json.loads(path.read_text())
        actors = report.pop("checkpoints")
        report.pop("settings")
        report["endpoints"] = dict(actors, registration_sha256="c" * 64)
        path.write_text(json.dumps(report))
    assert summarize_reports(paths)["game_count"] == 4
    report["endpoints"]["registration_sha256"] = "d" * 64
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings differ"):
        summarize_reports(paths)


def test_legacy_and_wrapped_native_report_are_read_individually(tmp_path):
    path = block(tmp_path, "result.json", 3)
    report = json.loads(path.read_text())
    path.write_text(json.dumps({"result": report}))
    assert summarize_reports([path])["first_round"] is False
    report["settings"] = {"seed_count": 1, "iterations": 128}
    report["search_by_player"] = {
        role: {"mcts_iterations": 128} for role in ("control", "variant")
    }
    path.write_text(json.dumps(report))
    assert summarize_reports([path])["first_round"] is None


def test_match_commands_emit_the_same_json_as_the_python_report(tmp_path):
    path = block(tmp_path, "block.json", 42)
    for app in (cli.app, report_experiments.app):
        result = CliRunner().invoke(app, ["match", str(path), "--json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == summarize_reports([path])
