"""Local, resumable reports for the hosted player move review."""

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

from native_backend.poc.build_info import source_digest
from skyjo.engine import game as sj
from skyjo.simulation import recording

from . import move_grading, player_metrics
from .native_runtime import OPPONENT_ID, RELEASE_SHA256
from .player_intervals import add_intervals


def _write(path: Path, body: str) -> None:
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete_on_close=False
    ) as f:
        f.write(body)
        f.close()
        Path(f.name).replace(path)


def _cached_game(path: Path, *, cache_dir: Path, branch_visits: int):
    raw = path.read_bytes()
    key = hashlib.sha256(raw).hexdigest()
    cached = cache_dir / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_bytes())
    try:
        game = player_metrics.analyze_game(json.loads(raw), branch_visits=branch_visits)
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path}: {error}") from error
    _write(cached, json.dumps(game, allow_nan=False))
    return game


def write_report(
    replays: list[Path], output: Path, *, workers: int = 1, branch_visits: int = 256
) -> dict:
    """Grade eligible exports and write report.json and report.md under output."""
    if min(workers, branch_visits) < 1:
        raise ValueError("workers and branch_visits must be positive")
    digest = hashlib.sha256(
        f"{RELEASE_SHA256}:{source_digest()}:{branch_visits}".encode()
    )
    for module in (move_grading, player_metrics, sj, recording):
        digest.update(Path(module.__file__).read_bytes())
    cache_dir = output / "cache" / digest.hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    analyze = partial(_cached_game, cache_dir=cache_dir, branch_visits=branch_visits)
    if workers > 1 and len(replays) > 1:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(replays)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            games = list(pool.map(analyze, replays))
    else:
        games = list(map(analyze, replays))
    games = [game for game in games if game is not None]
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "opponent": OPPONENT_ID,
        "release_sha256": RELEASE_SHA256,
        "grader_digest": digest.hexdigest(),
        "branch_visits": branch_visits,
        "pooled": player_metrics.summarize_pool(games),
        "players": player_metrics.summarize_games(games),
    }
    add_intervals(report, games)
    markdown = render_report(report)
    _write(output / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    _write(output / "report.md", markdown)
    return report


def _estimate(row: dict, metric: str, digits: int) -> str:
    value = row[metric]
    if value is None:
        return "—"
    estimate = f"{value:.{digits}f}"
    interval = row["intervals"][metric]
    if interval is None:
        return f"{estimate} [—]"
    low, high = interval
    return f"{estimate} [{low:.{digits}f}, {high:.{digits}f}]"


def _move_table(players: list[dict], phase: str | None = None) -> list[str]:
    lines = [
        "| Player | Games | Decisions | AI agreement (%) | Avg loss (pp) | Signed gap (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for player in players:
        row = player if phase is None else player["phases"][phase]
        lines.append(
            f"| {player['player']} | {row['game_counts']['agreement_pct']:,} | {row['decisions']:,} | "
            f"{_estimate(row, 'agreement_pct', 1)} | {_estimate(row, 'avg_loss_pp', 3)} | "
            f"{_estimate(row, 'avg_signed_gap_pp', 3)} |"
        )
    return lines


def render_report(report: dict) -> str:
    total = report["pooled"]
    players = [total, *sorted(report["players"], key=lambda r: -r["decisions"])]
    rows = [
        "# Skyjo player statistics",
        "",
        (
            f"Generated {report['created_at']}. The {total['games']} eligible games include "
            f"{total['finished_games']} finished, {total['resigned_games']} resigned and "
            f"{total['active_games']} active. The move averages cover {total['decisions']:,} "
            "committed human decisions. Choosing a pile and placing the card count separately. "
            "The pooled move averages weight each decision equally."
        ),
        "",
        (
            f"Brackets give approximate 95% confidence intervals from {report['uncertainty']['resamples']:,} "
            "bootstrap samples of whole contributing games. Games are sampled within each player "
            "for individual estimates and across the full game pool for pooled estimates. "
            "These pointwise intervals describe game-to-game variation with CP13's grades held fixed. "
            "With few games, the bootstrap can understate uncertainty. [—] marks an interval "
            "with fewer than two contributing games or no observed game-to-game variation. "
            "A lone dash means no observations."
        ),
        "",
        (
            "Agreement counts choices equivalent under the site's search symmetry. "
            f"On disagreements with the 512-visit CP13 search, each move receives "
            f"{report['branch_visits']} visits. Loss counts the positive part of the AI’s "
            "estimated win-credit advantage. The signed gap also credits moves favored by "
            "the comparison. Both are percentage points per decision, with ties worth half a win. "
            "Small gaps are sensitive to search noise. Each player's average depends on the "
            "positions they reached."
        ),
        "",
        "## Decisions by player",
        "",
        (
            "[Opening reveal](#opening-reveal) · [Draw or take](#draw-or-take) · "
            "[After drawing](#after-drawing) · [After taking the discard](#after-taking-the-discard) · "
            "[Score differentials](#score-differentials)"
        ),
        "",
        "### All decisions",
        "",
        *_move_table(players),
    ]
    labels = {
        "opening": "Opening reveal",
        "draw_or_take": "Draw or take",
        "after_draw": "After drawing",
        "after_take": "After taking the discard",
    }
    for phase, label in labels.items():
        rows.extend(["", f"### {label}", "", *_move_table(players, phase)])
    rows.extend(
        [
            "",
            "## Score differentials",
            "",
            (
                "Positive differential favors the human. Game margins use finished games. "
                "Round margins use every scored round, including those in unfinished games."
            ),
            "",
            "| Player | Finished games | Avg game diff | Games with scored rounds | Scored rounds | Avg round diff |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in players:
        rows.append(
            f"| {row['player']} | {row['finished_games']:,} | {_estimate(row, 'avg_game_point_diff', 1)} | "
            f"{row['game_counts']['avg_round_point_diff']:,} | {row['scored_rounds']:,} | "
            f"{_estimate(row, 'avg_round_point_diff', 1)} |"
        )
    return "\n".join(rows) + "\n"
