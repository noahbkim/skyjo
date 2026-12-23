"""Bootstrap intervals count games and retain the weighting of the reported estimators."""

import pytest
from skyjo_web.player_intervals import add_intervals
from skyjo_web.player_metrics import PHASES, summarize_games, summarize_pool


def game(game_id, player, decisions, agreements, game_diff=None):
    phases = {phase: {} for phase in PHASES.values()}
    phases["draw_or_take"] = {
        "decisions": decisions,
        "agreements": agreements,
        "loss": 0,
        "gap": -0.01 * agreements,
    }
    return {
        "game_id": game_id,
        "player": player,
        "status": "finished" if game_diff is not None else "active",
        "game_point_diff": game_diff,
        "scored_rounds": int(game_diff is not None),
        "round_point_diff_sum": game_diff or 0,
        "phases": phases,
    }


def test_whole_game_intervals_preserve_move_weights_and_use_only_contributing_games():
    # Six contributing games. In a resample of six, the central 95% includes
    # from one to five of the ten-decision games (binomial with p=1/2).
    games = [
        game("a", "Sam", 10, 10, -5),
        game("b", "Sam", 10, 10, 10),
        game("c", "Sam", 10, 10),
        game("d", "Sam", 1, 0),
        game("e", "Sam", 1, 0),
        game("f", "Sam", 1, 0),
        game("g", "Sam", 0, 0),
        game("h", "Zoe", 3, 3),
    ]
    report = {"pooled": summarize_pool(games), "players": summarize_games(games)}
    add_intervals(report, games)
    sam, zoe = report["players"]
    bounds = [100 * 10 / 15, 100 * 50 / 51]
    assert sam["intervals"]["agreement_pct"] == pytest.approx(bounds)
    phase = sam["phases"]["draw_or_take"]
    assert phase["intervals"]["avg_signed_gap_pp"] == pytest.approx(
        [-bounds[1] / 100, -bounds[0] / 100]
    )
    assert phase["contributing_games"] == 6
    assert report["pooled"]["phases"]["draw_or_take"]["contributing_games"] == 7
    assert phase["intervals"]["avg_loss_pp"] is None
    assert sam["intervals"]["avg_game_point_diff"] == [-5, 10]
    assert sam["game_counts"]["avg_game_point_diff"] == 2
    assert sam["phases"]["opening"]["contributing_games"] == 0
    assert zoe["phases"]["draw_or_take"]["intervals"]["agreement_pct"] is None

    previous = report["pooled"]["intervals"].copy()
    add_intervals(report, list(reversed(games)))
    assert report["pooled"]["intervals"] == previous


def test_no_eligible_games_keeps_the_pooled_intervals_empty():
    report = {"pooled": summarize_pool([]), "players": []}
    add_intervals(report, [])
    assert set(report["pooled"]["intervals"].values()) == {None}
    assert set(report["pooled"]["game_counts"].values()) == {0}
