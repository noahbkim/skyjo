"""Hosted score and move denominators follow the recorded seat and game status."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest
from skyjo_web import player_metrics
from skyjo_web.game_service import _rules_hash
from skyjo_web.native_runtime import CHECKPOINT_SHA256, OPPONENT_ID, RELEASE_SHA256

from skyjo.engine import game as sj
from skyjo.search.configuration import SearchConfig
from skyjo.simulation import recording
from skyjo.simulation.session import GameSession


def replay(seat, status, name="Sam"):
    seats = [{"kind": "search", "name": OPPONENT_ID, "opponent_id": OPPONENT_ID}] * 2
    seats[seat] = {"kind": "human", "name": name}
    session = GameSession([None, None], seed=4, metadata=seats)
    while status != "active" and not session.recording.complete:
        if status == "resigned" and sj.get_round_over(session.state):
            break
        action = (
            None
            if sj.get_round_over(session.state)
            else sj.quick_finish_action(session.state)
        )
        session.advance(action=action)
    payload = recording.to_dict(session.recording)
    payload["web"] = {
        "id": status,
        "human_seat": seat,
        "opponent_id": OPPONENT_ID,
        "status": status,
        "hidden": 0,
    }
    payload["match_metadata"] = {
        "release_sha256": RELEASE_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "rules_sha256": _rules_hash(),
        "backend": "native",
        "visits": 512,
        "temperature": 0,
        "search": asdict(
            SearchConfig(
                c_puct=1.0,
                fpu_reduction=0,
                group_root_noise=False,
                target_strategy="visits",
            )
        ),
    }
    # Match the original CP13 release, which predates this search setting.
    payload["match_metadata"]["search"].pop("settlement_samples_per_visit")
    return payload


def test_scores_and_move_means_use_each_metric_denominator(monkeypatch):
    def grade(moves, *, branch_visits):
        grades = []
        for state, action in moves:
            if (
                sj.get_player(state) == 0
                or sj.get_action(state) == sj.ACTION_FLIP_SECOND
            ):
                grades.append(SimpleNamespace(agreement=True, gap=0))
            else:
                gap = 0.10 if action == sj.MASK_DRAW else -0.02
                grades.append(SimpleNamespace(agreement=False, gap=gap))
        return grades

    monkeypatch.setattr(player_metrics, "grade_moves", grade)
    games = [
        player_metrics.analyze_game(replay(1, "finished")),
        player_metrics.analyze_game(replay(0, "resigned")),
        player_metrics.analyze_game(replay(1, "active", "Zoe")),
    ]
    row, empty = player_metrics.summarize_games(games)
    # Finished game 119–147 from seats 0–1. Seat 0 resigned after 68–74 in round one.
    assert row["player"] == "Sam"
    assert row["avg_game_point_diff"] == -28
    assert row["scored_rounds"] == 3
    assert row["avg_round_point_diff"] == pytest.approx((-28 + 6) / 3)
    assert row["decisions"] == 63
    assert row["agreement_pct"] == pytest.approx(100 * 23 / 63)
    assert row["avg_loss_pp"] == pytest.approx(100 * 20 * 0.1 / 63)
    assert row["avg_signed_gap_pp"] == pytest.approx(100 * 20 * (0.1 - 0.02) / 63)
    assert row["phases"]["after_draw"]["avg_signed_gap_pp"] == pytest.approx(-40 / 30)
    assert empty["games"] == empty["active_games"] == 1
    assert empty["agreement_pct"] is empty["avg_round_point_diff"] is None
    assert player_metrics.summarize_pool(games)["decisions"] == 63
    with pytest.raises(ValueError, match="Duplicate"):
        player_metrics.summarize_pool([games[0], games[0]])


def test_exclusion_and_opponent_identity_are_checked_before_grading():
    payload = replay(1, "active", "CoDeX")
    assert player_metrics.analyze_game(payload) is None
    payload["players"][1]["name"] = "Sam"
    payload["web"]["hidden"] = 1
    assert player_metrics.analyze_game(payload) is None
    payload["web"]["hidden"] = 0
    payload["match_metadata"]["search"]["dirichlet_epsilon"] = 0.25
    with pytest.raises(ValueError, match="CP13"):
        player_metrics.analyze_game(payload)
