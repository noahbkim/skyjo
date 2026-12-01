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


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *["| " + " | ".join(row) + " |" for row in rows],
        "",
    ]


def render_markdown(report: dict) -> str:
    history, latest = report["history"], report["latest"]
    lines = [
        "# Training status",
        "",
        f"Snapshot: {report['observed_at']}",
        "",
        f"Run: `{history['run']}`",
        "",
    ]
    status = report["status"]
    lines += [
        f"Controller's recorded phase: **{status.get('status', 'unreported')}**. Phase timestamps are not heartbeats; this report does not probe process liveness.",
        "",
    ]
    if history["partial_trailing_record"]:
        lines += [
            "An unfinished final trajectory record was excluded from this live snapshot.",
            "",
        ]
    if not latest:
        return "\n".join(lines + ["No completed training iteration yet.", ""])
    p, g, train = latest["progress"], latest["games"], latest["training"]
    initial = history["initial_progress"]
    initial_concepts = history["initial_concepts"]
    capacity = history["config"].get("replay", {}).get("capacity")
    lines += [
        f"Completed **CP{p['iteration']}** at {latest['completed_at']}: **{p['generated_games']:,} cumulative games**, **{p['generated_positions']:,} positions**, **{p['optimizer_steps']:,} optimizer updates**.",
        "",
        f"This run segment generated {_number(report['overall']['generation/games'], 0)} games in {_number(p.get('elapsed_seconds', 0) / 3600, 2)} recorded hours. Initial counters: {initial.get('generated_games', 'unknown')} games, {initial.get('optimizer_steps', 'unknown')} updates.",
        "",
        f"Replay: {_number(g.get('replay/positions'), 0)} / {_number(capacity, 0)} positions; free disk: {report['disk_free_bytes'] / 2**30:.2f} GiB.",
        "",
        f"Recent cycle throughput: {_number(report['recent']['cycle_games_per_hour'], 0)} games/hour; generation only: {_number(report['recent']['generation_games_per_hour'], 0)} games/hour.",
        "",
    ]
    for key in ("training_soft_deadline_estimate", "total_soft_deadline_estimate"):
        if key in report["launch"]:
            lines += [f"{key.replace('_', ' ')}: {report['launch'][key]}.", ""]
    if report["full_replay_staging_bytes"]:
        lines += [
            f"Full replay staging alone: {report['full_replay_staging_bytes'] / 2**30:.2f} GiB (run-specific safety reserve is additional).",
            "",
        ]
    lines += [
        "## Loss and concept trajectory",
        "",
        "Losses are means during fitting to a changing replay distribution. Concepts are ten hand-written heuristic cases, not a held-out gameplay loss or strength estimate.",
        "",
    ]
    if initial_concepts:
        lines += [
            f"Initial CP{initial.get('iteration')}: {initial_concepts.get('target_action_matches', '—')}/{initial_concepts.get('example_count', '—')} concept hits; target probability {_number(initial_concepts.get('mean_target_probability'))}; heuristic value MSE {_number(initial_concepts.get('heuristic_value_mse'))}.",
            "",
        ]
    table = []
    for row in history["rows"]:
        progress, training, concepts = row["progress"], row["training"], row["concepts"]
        table.append(
            [
                str(progress["iteration"]),
                f"{progress['generated_games']:,}",
                _number(progress.get("elapsed_seconds", 0) / 3600, 2),
                *[
                    _number(training.get(key))
                    for key in (
                        "loss/total_loss",
                        "loss/outcome_value_loss",
                        "loss/policy_loss",
                        "policy/all/target_kl",
                    )
                ],
                _number(training.get("loss/round_raw_score_mae_points"), 2),
                f"{concepts.get('target_action_matches', '—')}/{concepts.get('example_count', '—')}",
                _number(concepts.get("mean_target_probability")),
                _number(concepts.get("heuristic_value_mse")),
            ]
        )
    lines += _table(
        [
            "CP",
            "Games",
            "Hours",
            "Total",
            "Value MSE",
            "Policy CE",
            "Target KL",
            "Score MAE",
            "Concept hits",
            "Target P",
            "Concept MSE",
        ],
        table,
    )
    lines += [
        f"Latest LR: {_number(train.get('training/learn_rate_start'), 6)} → {_number(train.get('training/learn_rate_end'), 6)}; realized replay ratio {_number(train.get('training/replay_ratio'))}.",
        "",
    ]
    lines += [
        "## Generated-game trajectory",
        "",
        "Rows describe the cohort generated before that checkpoint's fit. Points and clears are per player-round; take uses draw/take decisions, flip is conditional on drawing, hidden replacement share uses all replacements. Lower points or more clears do not establish stronger play.",
        "",
    ]
    table = []
    for row in history["rows"]:
        s = summarize_window([row])
        table.append(
            [
                str(row["progress"]["iteration"]),
                f"{row['progress']['generated_games']:,}",
                *[
                    _number(s.get(key), digits)
                    for key, digits in (
                        ("round/score/mean", 2),
                        ("round/clears/mean", 3),
                        ("round/turns/mean", 1),
                    )
                ],
                *[
                    _number(100 * s[key] if s[key] is not None else None, 1)
                    for key in (
                        "round/no_progress_rate",
                        "action/take/rate",
                        "action/flip/rate",
                        "hidden_replacement_share",
                    )
                ],
            ]
        )
    lines += _table(
        [
            "CP after fit",
            "Games so far",
            "Points",
            "Clears",
            "Turns/round",
            "No-progress %",
            "Take %",
            "Flip %",
            "Hidden repl. %",
        ],
        table,
    )
    lines += [
        "## Game length",
        "",
        "Turns count one player's completed draw/take-and-place/flip turn; decisions count the separate search/action steps, including initial reveals. Both include all players. Generation seconds/game is batch wall time divided by games, not one game's elapsed latency under concurrency.",
        "",
    ]
    lines += _table(
        [
            "CP after fit",
            "Rounds/game",
            "Turns/game",
            "Decisions/game",
            "Generation s/game (amortized)",
        ],
        [
            [
                str(row["progress"]["iteration"]),
                *[
                    _number(summary[key], digits)
                    for key, digits in (
                        ("rounds_per_game", 2),
                        ("turns_per_game", 1),
                        ("decisions_per_game", 1),
                        ("generation_seconds_per_game_amortized", 2),
                    )
                ],
            ]
            for row in history["rows"]
            for summary in [summarize_window([row])]
        ],
    )
    lines += [
        f"Pooled recent window: CP{report['recent']['iterations'][0]}–CP{report['recent']['iterations'][-1]} ({_number(report['recent']['generation/games'], 0)} games). Means use their original denominators; fit losses use optimizer-step weights.",
        "",
    ]
    recent = report["recent"]
    lines += _table(
        ["Recent pooled metric", "Value"],
        [
            [label, _number(recent[key])]
            for label, key in (
                ("Rounds / game", "rounds_per_game"),
                ("Turns / game (all players)", "turns_per_game"),
                ("Decisions / game", "decisions_per_game"),
                ("Points / player-round", "round/score/mean"),
                ("Clears / player-round", "round/clears/mean"),
                ("No-progress fraction", "round/no_progress_rate"),
                ("Take fraction", "action/take/rate"),
                ("Flip fraction after drawing", "action/flip/rate"),
                ("Hidden replacement share", "hidden_replacement_share"),
                ("Fit value MSE", "loss/outcome_value_loss"),
                ("Fit policy target KL", "policy/all/target_kl"),
            )
        ],
    )
    if report["matched_games"]:
        lines += [
            "## Earlier runs at matched game counts",
            "",
            "These are post-fit checkpoint diagnostics. Replay targets and LR phases differ; loss differences are not controlled holdout comparisons. Actual time also includes backend differences. No strength estimate is inferred.",
            "",
        ]
        table = []
        for label, match in _labeled_matches(report):
            a, b = match["current"], match["baseline"]
            table.append(
                [
                    label,
                    f"{match['generated_games']:,}",
                    f"CP{a['progress']['iteration']} / CP{b['progress']['iteration']}",
                    f"{a['progress']['optimizer_steps']:,} / {b['progress']['optimizer_steps']:,}",
                    f"{_number(a['training'].get('policy/all/target_kl'))} / {_number(b['training'].get('policy/all/target_kl'))}",
                    f"{a['concepts'].get('target_action_matches', '—')} / {b['concepts'].get('target_action_matches', '—')}",
                    f"{_number(a['concepts'].get('heuristic_value_mse'))} / {_number(b['concepts'].get('heuristic_value_mse'))}",
                ]
            )
        lines += _table(
            [
                "Baseline run",
                "Games",
                "Current / baseline CP",
                "Updates",
                "Target KL",
                "Concept hits",
                "Concept MSE",
            ],
            table,
        )
    if report["concept_cases"]:
        lines += ["## Latest concept details", ""]
        lines += _table(
            ["Case", "Target P", "Hit", "Value: player 0", "Heuristic target"],
            [
                [
                    c["name"],
                    _number(c["target_probability"]),
                    str(c["target_action_match"]),
                    _number(c["value"][0]),
                    _number(c["value_target"][0]),
                ]
                for c in report["concept_cases"]
            ],
        )
    faceoffs = report["faceoff_summary"]
    if faceoffs:
        lines += [
            f"Faceoff summary available: `{report['root']}/native-strength-faceoffs/summary.json` (status: {faceoffs.get('status', 'unreported')}). Consult that evidence for strength and confidence intervals.",
            "",
        ]
    else:
        lines += [
            "No production full-search faceoff summary exists in this experiment yet; no playing-strength trajectory or confidence interval is available from these training metrics.",
            "",
        ]
    if report["log_tail"]:
        lines += [
            f"Training console last modified: {report['log_modified_at']}. Worker completions arrive in batches; short-window ETAs can be misleading.",
            "",
            "```text",
            *report["log_tail"],
            "```",
            "",
        ]
    return "\n".join(lines)


def save_plot(report: dict, output: Path) -> None:
    """Optional static diagnostic plot; matplotlib is imported only on request."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("games", "game_mean/game_length", "Search/action decisions per game"),
        ("games", "game/rounds/mean", "Rounds per game"),
        ("games", "round/score/mean", "Self-play points / player-round"),
        ("games", "round/clears/mean", "Self-play clears / player-round"),
        ("games", "round/no_progress_rate", "No-progress ending fraction"),
        ("games", "action/take/rate", "Take fraction of draw/take decisions"),
        ("training", "loss/outcome_value_loss", "Replay training value MSE"),
        ("training", "policy/all/target_kl", "Replay policy target KL"),
        ("concepts", "mean_target_probability", "Heuristic concept target probability"),
        ("concepts", "heuristic_value_mse", "Heuristic concept value MSE"),
    ]
    fig, axes = plt.subplots(5, 2, figsize=(12, 15), constrained_layout=True)
    series = {"Current": report["history"]["rows"]}
    for label, match in _labeled_matches(report):
        series.setdefault(f"Baseline: {label}", []).append(match["baseline"])
    legend = {}
    for ax, (section, key, title) in zip(axes.flat, panels):
        for index, (label, rows) in enumerate(series.items()):
            points = [
                (r["progress"]["generated_games"] / 1000, r[section][key])
                for r in rows
                if key in r[section]
            ]
            if points:
                x, y = zip(*points)
                (line,) = ax.plot(
                    x,
                    y,
                    "o-",
                    markersize=3.5,
                    linewidth=1.5,
                    label=label,
                    color=f"C{index % 10}",
                )
                legend[label] = line
        ax.set(title=title, xlabel="Cumulative generated games (thousands)")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        legend.values(),
        legend.keys(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    fig.suptitle(
        "Learning diagnostics — not playing strength\nGenerated cohorts precede each fit; training targets change; concepts are ten heuristic cases",
        fontsize=12,
    )
    fig.savefig(output, dpi=145)
    plt.close(fig)
