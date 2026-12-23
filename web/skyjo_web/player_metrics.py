"""Score and move statistics for the retained human line of hosted CP13 replays."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

from skyjo.engine import game as sj
from skyjo.simulation import recording

from .game_service import _rules_hash
from .move_grading import grade_moves
from .native_runtime import CHECKPOINT_SHA256, OPPONENT_ID, RELEASE_SHA256

PHASES = {
    sj.ACTION_FLIP_SECOND: "opening",
    sj.ACTION_DRAW_OR_TAKE: "draw_or_take",
    sj.ACTION_FLIP_OR_REPLACE: "after_draw",
    sj.ACTION_REPLACE: "after_take",
}


@cache
def _expected_match() -> dict:
    artifact = Path(__file__).resolve().parents[1] / "model" / "cp13.npz"
    with np.load(artifact, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"]))
    return {
        "release_sha256": RELEASE_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "rules_sha256": _rules_hash(),
        "backend": "native",
        **{key: manifest[key] for key in ("search", "visits", "temperature")},
    }


def analyze_game(payload: dict, branch_visits: int = 256) -> dict | None:
    """Grade one owner replay. Return additive game statistics for later aggregation."""
    web = payload.get("web")
    if not isinstance(web, dict) or web.get("hidden") not in (0, 1):
        raise ValueError("Expected a hosted replay with a visibility flag")
    if web["hidden"]:
        return None
    seat = web.get("human_seat")
    players = payload.get("players")
    if (
        type(seat) is not int
        or seat not in (0, 1)
        or not isinstance(players, list)
        or len(players) != 2
        or not all(isinstance(p, dict) for p in players)
        or players[seat].get("kind") != "human"
    ):
        raise ValueError("Expected two hosted seats and an identified human player")
    name = players[seat].get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Missing human display name")
    if name.casefold() == "codex":
        return None
    opponent = players[1 - seat]
    metadata = payload.get("match_metadata")
    if (
        web.get("opponent_id") != OPPONENT_ID
        or opponent.get("kind") != "search"
        or opponent.get("opponent_id") != OPPONENT_ID
        or not isinstance(metadata, dict)
        or any(metadata.get(key) != value for key, value in _expected_match().items())
    ):
        raise ValueError("Replay does not match the released CP13 opponent and rules")
    game_id, status = web.get("id"), web.get("status")
    if (
        not isinstance(game_id, str)
        or not game_id
        or status
        not in (
            "active",
            "resigned",
            "finished",
        )
    ):
        raise ValueError("Invalid hosted game identity or status")
    replay = recording.from_dict(payload)
    if replay.complete != (status == "finished"):
        raise ValueError("Hosted game status disagrees with the recording")

    margins = [
        frame.round_scores[1 - seat] - frame.round_scores[seat]
        for frame in replay.frames
        if frame.round_scores is not None
    ]
    final = replay.frames[-1].cumulative_scores if replay.complete else None
    moves = [
        (frame.state, frame.action)
        for frame in replay.frames
        if frame.action is not None and sj.get_player(frame.state) == seat
    ]
    grades = grade_moves(moves, branch_visits=branch_visits)
    phases = {phase: Counter() for phase in PHASES.values()}
    for (state, _), grade in zip(moves, grades, strict=True):
        stats = phases[PHASES[sj.get_action(state)]]
        stats["decisions"] += 1
        stats["agreements"] += int(grade.agreement)
        stats["gap"] += grade.gap
        stats["loss"] += max(grade.gap, 0.0)
    return {
        "game_id": game_id,
        "player": name,
        "status": status,
        "game_point_diff": final[1 - seat] - final[seat] if final is not None else None,
        "scored_rounds": len(margins),
        "round_point_diff_sum": sum(margins),
        "phases": phases,
    }


def _move_averages(stats: Counter) -> dict:
    n = stats["decisions"]
    return {
        "decisions": n,
        "agreement_pct": 100 * stats["agreements"] / n if n else None,
        "avg_loss_pp": 100 * stats["loss"] / n if n else None,
        "avg_signed_gap_pp": 100 * stats["gap"] / n if n else None,
    }


def _unique_games(games: Iterable[dict]):
    seen = set()
    for game in games:
        if game["game_id"] in seen:
            raise ValueError(f"Duplicate replay for game {game['game_id']}")
        seen.add(game["game_id"])
        yield game


def _summarize(player: str, games: Iterable[dict]) -> dict:
    statuses = Counter()
    phases = {phase: Counter() for phase in PHASES.values()}
    round_count = round_margin = game_margin = 0
    for game in games:
        statuses[game["status"]] += 1
        round_count += game["scored_rounds"]
        round_margin += game["round_point_diff_sum"]
        if game["game_point_diff"] is not None:
            game_margin += game["game_point_diff"]
        for phase, counts in phases.items():
            counts.update(game["phases"][phase])
    total = Counter()
    for counts in phases.values():
        total.update(counts)
    finished = statuses["finished"]
    return {
        "player": player,
        "games": statuses.total(),
        "finished_games": finished,
        "resigned_games": statuses["resigned"],
        "active_games": statuses["active"],
        "scored_rounds": round_count,
        "avg_game_point_diff": game_margin / finished if finished else None,
        "avg_round_point_diff": round_margin / round_count if round_count else None,
        **_move_averages(total),
        "phases": {phase: _move_averages(counts) for phase, counts in phases.items()},
    }


def summarize_games(games: Iterable[dict]) -> list[dict]:
    """Return one decision-weighted row per player, sorted by display name."""
    players = defaultdict(list)
    for game in _unique_games(games):
        players[game["player"]].append(game)
    return [_summarize(p, players[p]) for p in sorted(players, key=str.casefold)]


def summarize_pool(games: Iterable[dict]) -> dict:
    """Pool each score or decision with the same weight as any other of its kind."""
    return _summarize("All players", _unique_games(games))
