"""Build a human-readable training journal from the experiment's published evidence."""

from __future__ import annotations

import fcntl
import json
import re
import time
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

from skyjo.analytics.training_status import read_events, resolve_training_run


def _fields(values: dict, specs: tuple) -> str:
    return " | ".join(
        f"{label} {values[key]:{fmt}}"
        for key, label, fmt in specs
        if values.get(key) is not None
    )


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60}h{minutes % 60:02}m" if minutes >= 60 else f"{minutes}m"


def trajectory_lines(path: Path):
    published_generations = set()
    for event in read_events(path)[0]:
        kind, metrics, progress = event["kind"], event["metrics"], event["progress"]
        cp = progress.get("iteration")
        when = datetime.fromisoformat(event["timestamp"])
        if kind == "training":
            yield (
                when,
                f"CP{cp} fit | "
                + _fields(
                    metrics,
                    (
                        ("loss/total_loss", "loss", ".3f"),
                        ("loss/policy_loss", "policy CE", ".3f"),
                        ("policy/all/target_kl", "policy KL", ".3f"),
                        ("loss/outcome_value_loss", "value MSE", ".3f"),
                        ("loss/round_raw_score_mae_points", "score MAE", ".2f"),
                        ("training/optimizer_steps", "updates", ","),
                        ("training/learn_rate_end", "end LR", "g"),
                    ),
                ),
            )
        elif kind == "concept_checks":
            yield (
                when,
                (
                    f"CP{cp} heuristics | target actions "
                    f"{metrics['target_action_matches']}/{metrics['example_count']} | "
                    + _fields(
                        metrics,
                        (
                            ("mean_target_probability", "target probability", ".1%"),
                            ("heuristic_value_mse", "heuristic value MSE", ".3f"),
                        ),
                    )
                ),
            )
        elif kind == "iteration_completed":
            yield (
                when,
                f"CP{cp} complete | "
                + _fields(
                    progress,
                    (
                        ("generated_games", "cumulative games", ","),
                        ("optimizer_steps", "cumulative updates", ","),
                    ),
                )
                + " | "
                + _fields(metrics, (("replay/positions", "positions in replay", ","),)),
            )
        if kind == "generation_completed":
            generation = event["context"]["generation_iteration"]
            published_generations.add(generation)
        elif kind == "iteration_completed" and cp not in published_generations:
            generation = cp  # Older trainers publish the cohort only after fitting.
        else:
            generation = None
        if generation is not None:
            yield (
                when,
                f"CP{generation} training games (pre-fit actor) | "
                + _fields(
                    metrics,
                    (
                        ("generation/games", "games", ","),
                        ("round/score/mean", "points/player-round", ".1f"),
                        ("round/clears/mean", "clears/player-round", ".3f"),
                        ("round/no_progress_rate", "stalled rounds", ".1%"),
                        ("round/turns/mean", "turns/round", ".1f"),
                        ("game/rounds/mean", "rounds/game", ".2f"),
                        ("game_mean/game_length", "decisions/game", ".0f"),
                        ("action/take/rate", "take", ".1%"),
                        ("action/flip/rate", "flip", ".1%"),
                        ("action/replace_face_down/rate", "replace hidden", ".1%"),
                    ),
                ),
            )
        elif kind in {"started", "completed", "failed", "interrupted"}:
            detail = event.get("context", {}).get("message", "")
            yield when, f"Training {kind} {detail}".rstrip()
        elif message := event.get("context", {}).get("activity_message"):
            yield when, f"{kind} | {message}"


_PROGRESS = re.compile(
    r"\[SELF-PLAY\] (\d+)/(\d+) games in ([\d.]+)s \| ([\d.]+) games/s "
    r"\| ([\d.]+) decisions/s \| ETA (unknown|[\d.]+s)( \| complete)?"
)


def generation_lines(path: Path):
    target = "Self-play"
    next_report = 300
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            if start := re.search(r"\[LEARN\] Starting iteration (\d+)", line):
                target = f"CP{start[1]} self-play"
                next_report = 300
                message = f"{target} started"
            elif match := _PROGRESS.search(line):
                done, total, elapsed, games_s, decisions_s, eta, complete = (
                    match.groups()
                )
                # Let the initial update wait up to ten minutes for a usable ETA.
                if (
                    next_report == 300
                    and done == "0"
                    and float(elapsed) < 600
                    and not complete
                ):
                    continue
                if float(elapsed) < next_report and not complete:
                    continue
                next_report = float(elapsed) + 3600
                message = (
                    f"{target} | {int(done):,}/{int(total):,} games | "
                    f"{_duration(float(elapsed))} elapsed | {games_s} games/s | "
                    f"{decisions_s} decisions/s"
                )
                if complete:
                    message += " | generation complete"
                elif eta == "unknown":
                    message += " | ETA pending first completed games"
                else:
                    message += f" | ETA ~{_duration(float(eta[:-1]))}"
            else:
                continue
            # Python's train.log timestamps are in the trainer host's local time.
            yield datetime.fromisoformat(line[:23]).astimezone(), message


def replay_lines(path: Path):
    for event in read_events(path)[0]:
        if event.get("artifact_kind") != "replay_data":
            continue
        batch = event.get("metadata", {}).get("latest_generated_batch") or {}
        if batch.get("generation_iteration") is not None:
            yield (
                datetime.fromisoformat(event["timestamp"]),
                (
                    f"CP{batch['generation_iteration']} replay saved before fit | "
                    + _fields(
                        event["progress"],
                        (
                            ("generated_games", "cumulative games", ","),
                            ("generated_positions", "cumulative positions", ","),
                        ),
                    )
                ),
            )


def _match(label: str, paired: dict) -> str:
    low, high = paired["win_credit_ci95"]
    return (
        f"{label} | {paired['games']:,} games | win credit {paired['variant_win_credit']:.1%}"
        f" (95% CI {low:.1%}–{high:.1%}) | point advantage "
        f"{paired['control_minus_variant_points']:+.1f}"
    )


def faceoff_lines(path: Path):
    for match in json.loads(path.read_text())["matches"]:
        pair = f"{match['variant']}-vs-{match['control']}"
        # The aggregate is rewritten after any matchup. Date this individual result
        # by its latest contributing batch, including when a run has been relocated.
        batches = [
            path.parent / pair / Path(b).name / "summary.json"
            for b in match["completed_batches"]
        ]
        stamp = max(b.stat().st_mtime for b in batches)
        yield (
            datetime.fromtimestamp(stamp).astimezone(),
            _match(
                f"Faceoff {match['variant']} vs {match['control']}", match["paired"]
            ),
        )


def validation_lines(path: Path):
    result = json.loads(path.read_text())
    if "paired" in result:
        when = (
            datetime.fromisoformat(result["completed_at"])
            if result.get("completed_at")
            else datetime.fromtimestamp(path.stat().st_mtime).astimezone()
        )
        yield (
            when,
            _match(
                f"Validation {path.parent.parent.name}/{path.parent.name}",
                result["paired"],
            ),
        )


def phase_lines(path: Path):
    data = json.loads(path.read_text())
    stamp = data.get("updated_at")
    when = (
        datetime.fromisoformat(stamp)
        if stamp
        else datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    )
    phase = data["status"]
    if path.parent.name == "online-self-faceoffs":
        if phase == "running":
            yield when, f"Faceoff started | {data['variant']} vs {data['control']}"
        return
    detail = _fields(
        data,
        (
            ("variant", "variant", ""),
            ("control", "opponent", ""),
            ("completed_games", "panel games completed", ","),
            ("planned_games", "planned", ","),
            ("final_iteration", "final CP", ""),
            ("full_search_games", "faceoff games", ","),
            ("error", "error", ""),
        ),
    )
    yield when, f"Experiment {phase}" + (f" | {detail}" if detail else "")


def _sources(root: Path, run: Path):
    yield root / "status.json", phase_lines
    yield run / "trajectory.jsonl", trajectory_lines
    yield run / "artifacts.jsonl", replay_lines
    yield run / "logs/train.log", generation_lines
    yield root / "online-self-faceoffs/status.json", phase_lines
    for panel in ("online-self-faceoffs", "native-strength-faceoffs"):
        yield root / panel / "summary.json", faceoff_lines
    for pattern in (
        "gameplay*/checkpoint-*/*/summary.json",
        "cheap-validation/*/summary.json",
    ):
        for path in root.glob(pattern):
            yield path, validation_lines


def _finished(root: Path, run: Path) -> bool:
    controller = root / "status.json"
    path = controller if controller.exists() else run / "run.json"
    if not path.exists():
        return False
    phase = json.loads(path.read_text()).get("status", "")
    return phase in {
        "completed",
        "failed",
        "interrupted",
        "error",
        "stopped_after_training",
    } or phase.startswith("cancelled")


def write_activity_log(
    path: Path,
    *,
    follow: bool = False,
    extra_sources: tuple[
        tuple[Path, Callable[[Path], Iterable[tuple[datetime, str]]]], ...
    ] = (),
) -> Path:
    """Backfill once or follow new evidence until the experiment reaches a terminal state."""
    run = resolve_training_run(path)
    # An explicitly selected child may share a controller with other runs.
    # Only join external results when the caller selected the experiment root.
    root = run if path.resolve() in (run, run / "trajectory.jsonl") else path.resolve()
    output = root / "activity.log"
    signatures = {}
    with output.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"An observer already owns {output}") from error
        stream.seek(0)
        seen = set()
        for record in stream:
            if record.endswith(b"\n"):
                seen.add(record.decode())
            else:
                # A killed writer may have stopped even halfway through a UTF-8 character.
                stream.truncate(stream.tell() - len(record))
        while True:
            finished = _finished(root, run)
            entries = []
            for source, render in (*_sources(root, run), *extra_sources):
                if not source.exists():
                    continue
                stat = source.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
                if signature != signatures.get((source, render)):
                    entries.extend(render(source))
                    signatures[source, render] = signature
            for when, message in sorted(entries, key=lambda entry: entry[0]):
                line = f"{when.astimezone():%Y-%m-%d %H:%M:%S %Z}  {' '.join(message.splitlines())}\n"
                if line not in seen:
                    stream.write(line.encode())
                    seen.add(line)
            stream.flush()
            if finished or not follow:
                return output
            time.sleep(30)
