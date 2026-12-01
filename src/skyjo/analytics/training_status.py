"""Read-only online-training snapshots, without loading models or replay arrays.

Completed iteration events are the accounting boundary. Training metrics describe
fits, generated-game metrics describe the preceding actor, and concept checks
are heuristic diagnostics rather than held-out loss or playing strength.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path


def read_events(path: Path) -> tuple[list[dict], bool]:
    """Read one snapshot; tolerate only an unfinished last JSONL record."""
    lines = path.read_bytes().splitlines(keepends=True)
    events = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except (ValueError, UnicodeDecodeError) as error:
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                return events, True
            raise ValueError(f"Invalid JSONL at {path}:{index + 1}") from error
    return events, False


def _json_if_present(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def resolve_training_run(path: Path) -> Path:
    """Accept a training child or an experiment with one training child."""
    path = path.resolve()
    if path.name == "trajectory.jsonl":
        path = path.parent
    if (path / "trajectory.jsonl").is_file():
        return path
    candidates = sorted(path.glob("training/*/trajectory.jsonl"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one training run in {path}, found {len(candidates)}; "
            "pass the training child explicitly."
        )
    return candidates[0].parent


def load_history(path: Path) -> dict:
    run = resolve_training_run(path)
    events, partial = read_events(run / "trajectory.jsonl")
    by_kind: dict[str, dict[int, dict]] = {}
    for event in events:
        if event["kind"] not in {
            "training",
            "concept_checks",
            "checkpoint_saved",
            "iteration_completed",
        }:
            continue
        iteration = event["progress"]["iteration"]
        group = by_kind.setdefault(event["kind"], {})
        if iteration in group:
            raise ValueError(f"Duplicate {event['kind']} for CP{iteration} in {run}")
        group[iteration] = event
    rows = []
    for iteration, event in sorted(by_kind.get("iteration_completed", {}).items()):
        rows.append(
            {
                "progress": event["progress"],
                "completed_at": event["timestamp"],
                "games": event["metrics"],
                "training": by_kind.get("training", {})
                .get(iteration, {})
                .get("metrics", {}),
                "concepts": by_kind.get("concept_checks", {})
                .get(iteration, {})
                .get("metrics", {}),
            }
        )
    checkpoints = list(by_kind.get("checkpoint_saved", {}).values())
    initial = (
        min(checkpoints, key=lambda e: e["progress"]["iteration"])
        if checkpoints
        else {}
    )
    initial_iteration = initial.get("progress", {}).get("iteration")
    return {
        "run": str(run),
        "config": _json_if_present(run / "resolved-config.json"),
        "rows": rows,
        "initial_progress": initial.get("progress", {}),
        "initial_concepts": by_kind.get("concept_checks", {})
        .get(initial_iteration, {})
        .get("metrics", {}),
        "last_event_at": events[-1]["timestamp"] if events else None,
        "partial_trailing_record": partial,
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def summarize_window(rows: list[dict]) -> dict:
    """Pool eligible counts, player-rounds, and optimizer steps, not means."""

    def total(section, key):
        values = [row[section].get(key) for row in rows]
        return sum(values) if values and all(v is not None for v in values) else None

    def weighted(section, key, count):
        pairs = [(r[section].get(key), r[section].get(count)) for r in rows]
        if not pairs or any(v is None or n is None for v, n in pairs):
            return None
        return _ratio(sum(v * n for v, n in pairs), sum(n for _, n in pairs))

    result = {"iterations": [r["progress"]["iteration"] for r in rows]}
    for key in (
        "generation/games",
        "generation/positions",
        "round/count",
        "time/iteration_seconds",
        "time/generation_seconds",
    ):
        result[key] = total("games", key)
    for key, count in (
        ("round/score/mean", "round/score/count"),
        ("round/clears/mean", "round/clears/count"),
        ("round/turns/mean", "round/turns/count"),
        ("round/no_progress_rate", "round/known_ending_count"),
    ):
        result[key] = weighted("games", key, count)
    for action in ("draw", "take", "flip"):
        result[f"action/{action}/rate"] = weighted(
            "games", f"action/{action}/rate", f"action/{action}/eligible"
        )
    down = total("games", "action/replace_face_down/count")
    up = total("games", "action/replace_face_up/count")
    result["hidden_replacement_share"] = (
        _ratio(down, down + up) if down is not None and up is not None else None
    )
    games = result["generation/games"]
    flip = total("games", "action/flip/count")
    turns = (
        down + up + flip
        if all(value is not None for value in (down, up, flip))
        else None
    )
    for key, numerator in (
        ("decisions_per_game", result["generation/positions"]),
        ("rounds_per_game", result["round/count"]),
        ("turns_per_game", turns),
        ("generation_seconds_per_game_amortized", result["time/generation_seconds"]),
    ):
        result[key] = (
            _ratio(numerator, games) if numerator is not None and games else None
        )
    for key in (
        "loss/total_loss",
        "loss/outcome_value_loss",
        "loss/policy_loss",
        "loss/round_raw_score_mae_points",
    ):
        result[key] = weighted("training", key, "training/optimizer_steps")
    result["policy/all/target_kl"] = weighted(
        "training", "policy/all/target_kl", "policy/all/positions"
    )
    for time_key, rate_key in (
        ("time/iteration_seconds", "cycle_games_per_hour"),
        ("time/generation_seconds", "generation_games_per_hour"),
    ):
        games, seconds = result["generation/games"], result[time_key]
        result[rate_key] = (
            _ratio(3600 * games, seconds) if games is not None and seconds else None
        )
    return result


def match_by_games(current: list[dict], baseline: list[dict]) -> list[dict]:
    """Only exact cumulative-game matches; never equate checkpoint numbers."""
    reference = {}
    for row in baseline:
        games = row["progress"]["generated_games"]
        if games in reference:
            raise ValueError(
                f"Ambiguous baseline: multiple checkpoints at {games} games"
            )
        reference[games] = row
    return [
        {
            "generated_games": r["progress"]["generated_games"],
            "current": r,
            "baseline": reference[r["progress"]["generated_games"]],
        }
        for r in current
        if r["progress"]["generated_games"] in reference
    ]


def build_report(
    path: Path, *, baselines: tuple[Path, ...] = (), recent: int = 4
) -> dict:
    if recent < 1:
        raise ValueError("recent must be positive")
    history = load_history(path)
    run = Path(history["run"])
    root = run.parent.parent if run.parent.name == "training" else run
    plan = _json_if_present(root / "plan.json")
    if not baselines:
        baselines = tuple(
            sorted(
                {
                    Path(item["path"]).parent.parent
                    for item in plan.get("baseline_checkpoints", {}).values()
                }
            )
        )
    rows = history["rows"]
    baseline_runs = {}
    for baseline_path in baselines:
        baseline = load_history(baseline_path)
        baseline_runs[baseline["run"]] = baseline["rows"]
    matched_games = [
        {**match, "baseline_run": run}
        for run, baseline_rows in baseline_runs.items()
        for match in match_by_games(rows, baseline_rows)
    ]
    latest = rows[-1] if rows else None
    concept_cases = []
    if latest:
        concept_path = (
            run / "metrics" / f"concepts-{latest['progress']['iteration']:06d}.jsonl"
        )
        if concept_path.exists():
            concept_cases, _ = read_events(concept_path)
    log = root / "training-console.log"
    log_tail = []
    if log.exists():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 8192))
            log_tail = stream.read().decode(errors="replace").splitlines()[-6:]
    return {
        "schema_version": 1,
        "observed_at": datetime.now(UTC).isoformat(),
        "root": str(root),
        "history": history,
        "latest": latest,
        "recent": summarize_window(rows[-recent:]),
        "overall": summarize_window(rows),
        "baseline_runs": list(baseline_runs),
        "matched_games": matched_games,
        "concept_cases": concept_cases,
        "status": _json_if_present(root / "status.json"),
        "launch": _json_if_present(root / "launch.json"),
        "disk_free_bytes": shutil.disk_usage(root).free,
        "full_replay_staging_bytes": plan.get("full_replay_bytes"),
        "log_modified_at": datetime.fromtimestamp(log.stat().st_mtime, UTC).isoformat()
        if log.exists()
        else None,
        "log_tail": log_tail,
        # Deliberately do not recursively discover verification/smoke evidence.
        "faceoff_summary": _json_if_present(
            root / "native-strength-faceoffs/summary.json"
        ),
    }


def _number(value, digits=3):
    return "—" if value is None else f"{value:,.{digits}f}"


def _labeled_matches(report: dict):
    runs = report["baseline_runs"]
    names = [Path(run).name for run in runs]
    labels = {
        run: name if names.count(name) == 1 else run
        for run, name in zip(runs, names, strict=True)
    }
    # Older snapshots combined non-overlapping run segments without a per-row source.
    fallback = names[0] if len(runs) == 1 else "Earlier runs"
    for match in report["matched_games"]:
        yield labels.get(match.get("baseline_run"), fallback), match


def render_markdown(report: dict) -> str:
    history = report["history"]
    lines = [
        f"# Training status for {Path(history['run']).name}",
        "",
        report["observed_at"],
    ]
    if history["partial_trailing_record"]:
        lines.append("The last trajectory record is still being written.")
    latest = report["latest"]
    if latest is None:
        return "\n".join([*lines, "", "No completed training iteration yet.", ""])

    progress = latest["progress"]
    recent = report["recent"]
    lines += [
        "",
        f"CP{progress['iteration']} completed at {latest['completed_at']}.",
        (
            f"{progress['generated_games']:,} cumulative games, "
            f"{_number(progress.get('generated_positions'), 0)} positions, "
            f"{_number(progress.get('optimizer_steps'), 0)} optimizer updates."
        ),
        "",
        (
            f"Over the last {len(recent['iterations'])} completed iterations, "
            f"{_number(recent['cycle_games_per_hour'], 1)} games/hour including fitting "
            f"and {_number(recent['generation_games_per_hour'], 1)} during self-play."
        ),
        (
            f"Replay fit value MSE {_number(recent['loss/outcome_value_loss'])}, "
            f"policy target KL {_number(recent['policy/all/target_kl'])}."
        ),
    ]
    # Show the most recent equal-experience comparison for each baseline.
    matches = dict(_labeled_matches(report))
    if matches:
        lines += [
            "",
            "| Baseline | Games | Current / baseline checkpoint | Current / baseline fit target KL |",
            "| --- | ---: | --- | --- |",
        ]
        for label, match in matches.items():
            current, baseline = match["current"], match["baseline"]
            lines.append(
                f"| {label} | {match['generated_games']:,} | "
                f"CP{current['progress']['iteration']} / CP{baseline['progress']['iteration']} | "
                f"{_number(current['training'].get('policy/all/target_kl'))} / "
                f"{_number(baseline['training'].get('policy/all/target_kl'))} |"
            )
    return "\n".join([*lines, ""])
