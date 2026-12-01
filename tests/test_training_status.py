"""Accounting contracts for a live, read-only training observer."""

import json

import pytest

from skyjo.analytics.training_status import (
    build_report,
    load_history,
    match_by_games,
    read_events,
    render_markdown,
    resolve_training_run,
    summarize_window,
)


def test_jsonl_allows_an_unfinished_tail_but_surfaces_corrupt_records(tmp_path):
    path = tmp_path / "trajectory.jsonl"
    path.write_bytes(b'{"kind":"complete"}\n{"ki')
    assert read_events(path) == ([{"kind": "complete"}], True)
    for content in (b'{"ki\n', b'bad\n{"kind":"complete"}\n'):
        path.write_bytes(content)
        with pytest.raises(ValueError, match="Invalid JSONL"):
            read_events(path)


def test_completed_boundary_excludes_partial_fit_and_retains_continuation_counters(
    tmp_path,
):
    run = tmp_path / "training" / "child"
    run.mkdir(parents=True)
    records = []
    for kind, iteration, games, metrics in [
        ("checkpoint_saved", 37, 75776, {}),
        ("concept_checks", 37, 75776, {"target_action_matches": 7}),
        ("training", 38, 76288, {"loss/total_loss": 1.2}),
        ("concept_checks", 38, 76288, {"target_action_matches": 6}),
        ("iteration_completed", 38, 76288, {"generation/games": 512}),
        ("training", 39, 76800, {"loss/total_loss": 0.9}),
        ("concept_checks", 39, 76800, {"target_action_matches": 9}),
    ]:
        records.append(
            {
                "kind": kind,
                "timestamp": "2026-11-24T00:00:00+00:00",
                "progress": {"iteration": iteration, "generated_games": games},
                "metrics": metrics,
            }
        )
    (run / "trajectory.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    # Smoke evidence is unrelated to this live training run.
    smoke = tmp_path / "verification" / "analysis-smoke" / "native-strength-faceoffs"
    smoke.mkdir(parents=True)
    (smoke / "summary.json").write_text('{"status":"completed","games":11296}')
    report = build_report(tmp_path)
    assert report["history"]["initial_progress"]["generated_games"] == 75776
    assert report["latest"]["progress"]["iteration"] == 38
    assert report["latest"]["training"]["loss/total_loss"] == 1.2
    assert report["latest"]["concepts"]["target_action_matches"] == 6
    assert report["overall"]["generation/games"] == 512
    assert report["faceoff_summary"] == {}
    assert load_history(run)["rows"] == report["history"]["rows"]
    (tmp_path / "training" / "another").mkdir()
    (tmp_path / "training" / "another" / "trajectory.jsonl").touch()
    with pytest.raises(ValueError, match="found 2"):
        resolve_training_run(tmp_path)


def test_window_weights_each_population_and_does_not_invent_missing_metrics():
    rows = [
        {
            "progress": {"iteration": 1},
            "games": {
                "generation/games": 10,
                "generation/positions": 100,
                "time/iteration_seconds": 100,
                "time/generation_seconds": 80,
                "round/score/mean": 10,
                "round/score/count": 2,
                "round/no_progress_rate": 0.5,
                "round/known_ending_count": 2,
                "action/take/rate": 0.5,
                "action/take/eligible": 10,
                "action/replace_face_down/count": 2,
                "action/replace_face_up/count": 8,
            },
            "training": {
                "loss/total_loss": 4,
                "training/optimizer_steps": 1,
                "policy/all/target_kl": 1,
                "policy/all/positions": 10,
            },
        },
        {
            "progress": {"iteration": 2},
            "games": {
                "generation/games": 20,
                "generation/positions": 600,
                "time/iteration_seconds": 200,
                "time/generation_seconds": 160,
                "round/score/mean": 30,
                "round/score/count": 6,
                "round/no_progress_rate": 0,
                "round/known_ending_count": 8,
                "action/take/rate": 1,
                "action/take/eligible": 90,
                "action/replace_face_down/count": 8,
                "action/replace_face_up/count": 2,
            },
            "training": {
                "loss/total_loss": 2,
                "training/optimizer_steps": 3,
                "policy/all/target_kl": 0,
                "policy/all/positions": 90,
            },
        },
    ]
    summary = summarize_window(rows)
    assert summary["round/score/mean"] == 25
    assert summary["round/no_progress_rate"] == 0.1
    assert summary["action/take/rate"] == 0.95
    assert summary["hidden_replacement_share"] == 0.5
    assert summary["loss/total_loss"] == 2.5
    assert summary["policy/all/target_kl"] == 0.1
    assert summary["cycle_games_per_hour"] == 360
    assert summary["generation_games_per_hour"] == 450
    assert summary["round/clears/mean"] is None


def test_baseline_comparison_matches_experience_not_iteration():
    current = [
        {"progress": {"iteration": cp, "generated_games": games}}
        for cp, games in [(1, 512), (4, 2048), (8, 4096)]
    ]
    baseline = [{"progress": {"iteration": 1, "generated_games": 2048}}]
    matches = match_by_games(current, baseline)
    assert len(matches) == 1
    assert matches[0]["current"]["progress"]["iteration"] == 4
    assert matches[0]["baseline"]["progress"]["iteration"] == 1
    with pytest.raises(ValueError, match="Ambiguous baseline"):
        match_by_games(current, baseline * 2)


def test_overlapping_baseline_runs_have_separate_named_matches(tmp_path):
    current, first, second = (
        tmp_path / name for name in ("current", "first", "second")
    )
    for run, iteration in ((current, 4), (first, 2), (second, 1)):
        run.mkdir()
        event = {
            "kind": "iteration_completed",
            "timestamp": "2026-11-24T00:00:00+00:00",
            "progress": {
                "iteration": iteration,
                "generated_games": 2048,
                "generated_positions": 16384,
                "optimizer_steps": 512,
            },
            "metrics": {},
        }
        (run / "trajectory.jsonl").write_text(json.dumps(event) + "\n")

    report = build_report(current, baselines=(first, second))
    assert [
        (m["baseline_run"], m["baseline"]["progress"]["iteration"])
        for m in report["matched_games"]
    ] == [(str(first), 2), (str(second), 1)]
    markdown = render_markdown(report)
    assert "| first | 2,048 | CP4 / CP2 |" in markdown
    assert "| second | 2,048 | CP4 / CP1 |" in markdown

    # Existing saved snapshots recorded a baseline path only at the report level.
    report = build_report(current, baselines=(first,))
    del report["matched_games"][0]["baseline_run"]
    assert "| first | 2,048 | CP4 / CP2 |" in render_markdown(report)


def test_game_length_pools_games_and_counts_both_action_steps_in_a_turn():
    rows = [
        {
            "progress": {"iteration": 1},
            "training": {},
            "games": {
                "generation/games": 1,
                "generation/positions": 24,
                "round/count": 2,
                "time/generation_seconds": 4,
                "action/flip/count": 2,
                "action/replace_face_down/count": 3,
                "action/replace_face_up/count": 5,
            },
        },
        {
            "progress": {"iteration": 2},
            "training": {},
            "games": {
                "generation/games": 3,
                "generation/positions": 192,
                "round/count": 6,
                "time/generation_seconds": 12,
                "action/flip/count": 20,
                "action/replace_face_down/count": 30,
                "action/replace_face_up/count": 40,
            },
        },
    ]
    summary = summarize_window(rows)
    assert summary["decisions_per_game"] == 54
    assert summary["turns_per_game"] == 25
    assert summary["rounds_per_game"] == 2
    assert summary["generation_seconds_per_game_amortized"] == 4
    del rows[1]["games"]["action/flip/count"]
    assert summarize_window(rows)["turns_per_game"] is None
