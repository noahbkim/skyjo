"""Refreshing a report must reuse grading without preserving obsolete decisions."""

import json

from skyjo_web import player_metrics
from skyjo_web.stats_report import write_report


def test_report_reuses_only_unchanged_replay_and_search_budget(tmp_path, monkeypatch):
    replay = tmp_path / "a.json"
    output = tmp_path / "stats"
    evaluated = []

    def analyze(payload, branch_visits):
        evaluated.append((payload["moves"], branch_visits))
        counts = {name: {} for name in player_metrics.PHASES.values()}
        counts["draw_or_take"] = {"decisions": payload["moves"]}
        return {
            "game_id": "a",
            "player": "June",
            "status": "active",
            "game_point_diff": None,
            "scored_rounds": 0,
            "round_point_diff_sum": 0,
            "phases": counts,
        }

    monkeypatch.setattr(player_metrics, "analyze_game", analyze)
    replay.write_text('{"moves":2}')
    write_report([replay], output, branch_visits=32)
    write_report([replay], output, branch_visits=32)
    # Same hosted game after an undo.
    replay.write_text('{"moves":1}')
    write_report([replay], output, branch_visits=32)
    report = write_report([replay], output, branch_visits=128)

    assert evaluated == [(2, 32), (1, 32), (1, 128)]
    assert json.loads((output / "report.json").read_bytes()) == report
    assert report["players"][0]["decisions"] == 1
    sections = (output / "report.md").read_text().split("### ")
    by_title = {section.partition("\n")[0]: section for section in sections[1:]}
    assert "| June | 1 | 1 | 0.0 [—] |" in by_title["Draw or take"]
    for phase in ("Opening reveal", "After drawing", "After taking the discard"):
        assert "| June | 0 | 0 | — |" in by_title[phase]
