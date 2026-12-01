import json

from skyjo.analytics.activity_log import write_activity_log


def test_backfill_live_progress_and_restart(tmp_path):
    run = tmp_path / "training/child"
    logs = run / "logs"
    logs.mkdir(parents=True)
    trace = run / "trajectory.jsonl"
    event = {
        "kind": "concept_checks",
        "progress": {"iteration": 16},
        "metrics": {"target_action_matches": 7, "example_count": 10},
        "timestamp": "2026-11-30T10:00:00+00:00",
    }
    trace.write_text(json.dumps(event) + '\n{"kind"')
    lines = ["2026-11-30 10:00:00,000 INFO [LEARN] Starting iteration 17"]
    for seconds in [60, 300, 360, 600, 3900, 3960, 4000]:
        complete = " | complete" if seconds == 4000 else ""
        done = 0 if seconds <= 300 else (10 if complete else 5)
        lines.append(
            f"2026-11-30 11:00:00,000 INFO [SELF-PLAY] {done}/10 games in {seconds}.0s"
            f" | 0.1 games/s | 110.0 decisions/s | ETA 300s{complete}"
        )
    (logs / "train.log").write_text("\n".join(lines) + "\n")
    out = write_activity_log(tmp_path)
    initial = out.read_text()
    assert initial.count("CP17 self-play |") == 3
    assert "ETA ~5m" in initial and "generation complete" in initial
    assert "CP16 heuristics | target actions 7/10" in initial
    # Complete the trainer's partial record and simulate a torn observer append.
    with trace.open("a") as stream:
        stream.write(
            ': "completed", "progress": {}, "metrics": {}, "timestamp": "2026-12-01T10:00:00Z"}\n'
        )
    with out.open("ab") as stream:
        stream.write(b"partial\xe2")
    write_activity_log(tmp_path)
    result = out.read_text()
    assert result.startswith(initial) and result.count("Training completed") == 1
    assert "partial" not in result
    write_activity_log(tmp_path)
    assert out.read_text() == result


def test_match_results_and_controller_completion(tmp_path):
    run = tmp_path / "training/child"
    run.mkdir(parents=True)
    (run / "trajectory.jsonl").touch()
    paired = {
        "games": 128,
        "variant_win_credit": 0.75,
        "win_credit_ci95": [0.66, 0.83],
        "control_minus_variant_points": 12.5,
    }
    face = tmp_path / "online-self-faceoffs"
    batch = face / "A-vs-B/batch-0000"
    batch.mkdir(parents=True)
    (batch / "summary.json").touch()
    match = {
        "variant": "A",
        "control": "B",
        "paired": paired,
        "completed_batches": [str(batch)],
    }
    (face / "summary.json").write_text(json.dumps({"matches": [match]}))
    # Final panel can reuse an online self-match.
    (tmp_path / "native-strength-faceoffs").symlink_to(face)
    validation = tmp_path / "gameplay-512/checkpoint-000016-abc/anchor-value"
    validation.mkdir(parents=True)
    (validation / "summary.json").write_text(json.dumps({"paired": paired}))
    (tmp_path / "status.json").write_text('{"status":"completed","final_iteration":16}')
    log = write_activity_log(tmp_path, follow=True).read_text()
    assert log.count("Faceoff A vs B") == 1
    assert "128 games | win credit 75.0% (95% CI 66.0%–83.0%)" in log
    assert "Validation checkpoint-000016-abc/anchor-value" in log
    assert "Experiment completed | final CP 16" in log


def test_follow_keeps_watching_when_trainer_finishes_before_panel(
    tmp_path, monkeypatch
):
    run = tmp_path / "training/child"
    run.mkdir(parents=True)
    (run / "trajectory.jsonl").touch()
    (run / "run.json").write_text('{"status":"completed"}')
    controller = tmp_path / "status.json"
    controller.write_text('{"status":"training"}')

    def finish_panel(_seconds):
        assert "Experiment training" in (tmp_path / "activity.log").read_text()
        controller.write_text('{"status":"completed","full_search_games":256}')

    monkeypatch.setattr("skyjo.analytics.activity_log.time.sleep", finish_panel)
    log = write_activity_log(tmp_path, follow=True).read_text()
    assert "Experiment completed | faceoff games 256" in log


def test_game_stats_appear_before_fit_and_only_once(tmp_path):
    trace = tmp_path / "trajectory.jsonl"
    generation = {
        "timestamp": "2026-12-01T10:00:00Z",
        "kind": "generation_completed",
        "context": {"generation_iteration": 8},
        "progress": {"iteration": 7},
        "metrics": {"generation/games": 4096, "round/score/mean": 39.2},
    }
    trace.write_text(json.dumps(generation) + "\n")
    out = write_activity_log(tmp_path)
    assert "CP8 training games" in out.read_text()
    assert "CP8 complete" not in out.read_text()
    with trace.open("a") as stream:
        stream.write(
            json.dumps(
                {
                    **generation,
                    "timestamp": "2026-12-01T11:00:00Z",
                    "kind": "iteration_completed",
                    "progress": {"iteration": 8},
                }
            )
            + "\n"
        )
    log = write_activity_log(tmp_path).read_text()
    assert log.count("points/player-round 39.2") == 1
    assert log.index("CP8 training games") < log.index("CP8 complete")


def test_fit_checkpoint_visible_while_faceoff_delays_loss_report(tmp_path):
    event = {
        "kind": "checkpoint_saved",
        "timestamp": "2026-12-01T16:50:54Z",
        "context": {"role": "periodic"},
        "metrics": {},
        "progress": {"iteration": 8, "optimizer_steps": 372294},
    }
    (tmp_path / "trajectory.jsonl").write_text(json.dumps(event) + "\n")
    log = write_activity_log(tmp_path).read_text()
    assert "CP8 fit finished and checkpoint saved | cumulative updates 372,294" in log
    assert "CP8 complete" not in log


def test_follow_restores_truncated_phase_line(tmp_path, monkeypatch):
    (tmp_path / "trajectory.jsonl").touch()
    status = tmp_path / "status.json"
    status.write_text('{"status":"training"}')

    def advance(_seconds):
        (tmp_path / "activity.log").write_text("")
        status.write_text('{"status":"completed"}')

    monkeypatch.setattr("skyjo.analytics.activity_log.time.sleep", advance)
    lines = write_activity_log(tmp_path, follow=True).read_text().splitlines()
    assert len(lines) == 2
    assert "Experiment training" in lines[0]
    assert "Experiment completed" in lines[1]
