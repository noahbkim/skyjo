"""Compare branch checkpoints after equal amounts of new self-play."""

import dataclasses
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from skyjo.analytics.comparisons import paired_interval
from skyjo.experiments import evaluation, runs
from skyjo.experiments.activity import append_activity, faceoff_message
from skyjo.experiments.contestants import ContestantConfig
from skyjo.learning.checkpoint import decode_checkpoint
from skyjo.search.configuration import SearchConfig
from skyjo.simulation.jobs import derive_game_seed

logger = logging.getLogger(__name__)


def _recorded_run(directory: Path) -> Path:
    directory = directory.resolve()
    if (directory / "artifacts.jsonl").is_file():
        return directory
    completed = [
        path.parent
        for path in sorted(directory.glob("*/run.json"))
        if json.loads(path.read_text())["status"] == "completed"
    ]
    if len(completed) != 1:
        raise ValueError(
            f"Expected one completed run in {directory}, found {len(completed)}. Pass its exact run directory."
        )
    return completed[0]


def _milestones(directory: Path, requested: set[int]) -> dict[int, dict]:
    directory = _recorded_run(directory)
    with (directory / "artifacts.jsonl").open() as stream:
        checkpoints = [
            record
            for line in stream
            if (record := json.loads(line))["kind"] == "registered"
            and record["artifact_kind"] == "checkpoint"
        ]
    (initial,) = [r for r in checkpoints if r["metadata"]["role"] == "initial"]
    origin = initial["progress"]
    elapsed = {}
    prefit = None
    with (directory / "trajectory.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "checkpoint_saved":
                elapsed[event["context"]["artifact_id"]] = event["progress"][
                    "elapsed_seconds"
                ]
            elif event["kind"] == "replay_prefit_completed":
                prefit = event["context"]
    result = {}
    for record in checkpoints:
        progress = record["progress"]
        added = progress["generated_games"] - origin["generated_games"]
        if added not in requested or added in result:
            continue
        path = directory / record["path"]
        if runs.file_digest(path) != record["sha256"]:
            raise ValueError(f"Checkpoint digest differs from training record: {path}")
        result[added] = {
            "path": str(path),
            "sha256": record["sha256"],
            "progress": progress,
            "online_optimizer_steps": progress["optimizer_steps"]
            - origin["optimizer_steps"],
            "online_generated_positions": progress["generated_positions"]
            - origin["generated_positions"],
            "branch_elapsed_seconds": elapsed[record["artifact_id"]],
            "prefit": prefit,
        }
    if missing := requested - result.keys():
        raise ValueError(
            f"Missing checkpoint(s) at {sorted(missing)} added games in {directory}"
        )
    return result


def _pair_credits(games: list[dict], seed_count: int, seed: int) -> np.ndarray:
    """Align every match on the same verified seed indices for paired contrasts."""
    scores = []
    ordered = sorted(games, key=lambda game: game["seed_index"])
    if len(ordered) != 2 * seed_count:
        raise ValueError("Incomplete paired match")
    for index, (first, second) in enumerate(
        zip(ordered[::2], ordered[1::2], strict=True)
    ):
        if (
            first["seed_index"] != index
            or second["seed_index"] != index
            or first["seed"] != second["seed"]
            or first["seed"] != derive_game_seed(seed, index, 0x4556414C)
            or {tuple(first["seats"]), tuple(second["seats"])}
            != {("control", "variant"), ("variant", "control")}
        ):
            raise ValueError("Expected both seats for every evaluation seed")
        scores.append((first["variant_win_credit"] + second["variant_win_credit"]) / 2)
    return np.array(scores)


def _trajectory(
    credits: dict[int, dict[str, np.ndarray]], student, control, *, seed: int
) -> str:
    """Summarize strength and within-seed change from the post-prefit starting point."""

    def estimate(values):
        low, high = paired_interval(values, seed)
        return f"{100 * values.mean():.1f} [{100 * low:.1f}, {100 * high:.1f}]"

    lines = [
        "# Warm-start playing strength",
        "",
        (
            "Each matchup uses 512 search iterations, zero action temperature and no root noise. "
            "Ties earn half a win. Brackets give pointwise 95% intervals from 10,000 resamples "
            "of whole swapped-seat pairs, conditional on these trained models."
        ),
        "",
        "| New games per arm | Student vs parent (%) |"
        + (" Control vs parent (%) | Student vs control (%) |" if control else "")
        + " Student hours |"
        + (" Control hours |" if control else ""),
        "| ---: " * (6 if control else 3) + "|",
    ]
    for added, scores in credits.items():
        cells = [str(added), estimate(scores["student-vs-parent"])]
        if control:
            cells += [
                estimate(scores["control-vs-parent"]),
                estimate(scores["student-vs-control"]),
            ]
        for arm in (student, control) if control else (student,):
            cells.append(f"{arm[added]['branch_elapsed_seconds'] / 3600:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        (
            "Branch hours run through the saved checkpoint. The student clock includes "
            "its replay prefit. The control clock starts after the shared small-model fit."
        ),
    ]
    if 0 in credits:
        lines += [
            "",
            "### Change against the frozen parent",
            "",
            (
                "Changes are percentage points from each arm’s zero-new-game score. "
                "Each bootstrap draw keeps the same seed pairs across arms and milestones."
            ),
            "",
            "| New games per arm | Student gain |"
            + (" Control gain | Student gain minus control gain |" if control else ""),
            "| ---: " * (4 if control else 2) + "|",
        ]
        for added, scores in credits.items():
            student_gain = scores["student-vs-parent"] - credits[0]["student-vs-parent"]
            cells = [str(added), estimate(student_gain)]
            if control:
                control_gain = (
                    scores["control-vs-parent"] - credits[0]["control-vs-parent"]
                )
                cells += [estimate(control_gain), estimate(student_gain - control_gain)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _match(path, protocol, settings, evaluate_checkpoints, activity_path):
    if path.exists():
        report = json.loads(path.read_text())
        if report["protocol"] != protocol:
            raise ValueError(
                f"Existing report has different inputs or settings: {path}"
            )
        return _pair_credits(report["games"], settings.seed_count, settings.seed)
    logger.info(
        "Playing %s at %d added games (%d evaluation games)",
        protocol["matchup"],
        protocol["added_games_per_arm"],
        2 * settings.seed_count,
    )
    label = f"Faceoff {protocol['matchup']} at {protocol['added_games_per_arm']:,} added games"
    append_activity(activity_path, f"{label} started | {2 * settings.seed_count} games")
    report = evaluate_checkpoints(settings).to_dict()
    for role in ("variant", "control"):
        if report["checkpoints"][role]["sha256"] != protocol[role]["sha256"]:
            raise ValueError(
                f"Checkpoint changed while evaluating {protocol['matchup']}"
            )
    credits = _pair_credits(report["games"], settings.seed_count, settings.seed)
    report["win_credit_ci95"] = paired_interval(credits, settings.seed)
    report["protocol"] = protocol
    # Publish a complete result once, including when two manual invocations overlap.
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        try:
            path.hardlink_to(staged)
        except FileExistsError:
            return _match(path, protocol, settings, evaluate_checkpoints, activity_path)
    append_activity(
        activity_path,
        faceoff_message(
            label,
            len(report["games"]),
            float(credits.mean()),
            report["win_credit_ci95"],
            report.get("control_minus_variant_margin"),
        ),
    )
    return credits


def compare_milestones(
    *,
    student_run: Path,
    control_run: Path | None,
    parent: Path,
    added_games: list[int],
    output: Path,
    backend: str = "native",
    seed_count: int = 64,
    seed: int = 20261130,
    activity_path: Path | None = None,
    workers: int = 8,
) -> list[Path]:
    """Write one reusable report with raw full games for each prescribed matchup."""
    requested = set(added_games)
    if not requested or min(requested) < 0:
        raise ValueError("Specify at least one nonnegative added-game milestone")
    student = _milestones(student_run, requested)
    control = _milestones(control_run, requested) if control_run is not None else {}
    parent = parent.resolve()
    payload = decode_checkpoint(parent)
    anchor = {
        "path": str(parent),
        "sha256": runs.file_digest(parent),
        "progress": payload["progress"],
    }
    search = SearchConfig(
        **dict(payload["configuration"]["player"]["search"], dirichlet_epsilon=0.0)
    )
    contestant = ContestantConfig(iterations=512, temperature=0.0, search=search)
    if backend == "native":
        from native_backend.poc.evaluation import evaluate_checkpoints
    elif backend == "reference":
        evaluate_checkpoints = evaluation.evaluate_checkpoints
    else:
        raise ValueError(f"Unknown evaluation backend {backend!r}")
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    credits = {}
    for added in sorted(requested):
        credits[added] = {}
        matchups = [("student-vs-parent", student[added], anchor)]
        if control:
            matchups += [
                ("control-vs-parent", control[added], anchor),
                ("student-vs-control", student[added], control[added]),
            ]
        for name, variant, opponent in matchups:
            settings = evaluation.EvaluationConfig(
                control=dataclasses.replace(contestant, checkpoint=opponent["path"]),
                variant=dataclasses.replace(contestant, checkpoint=variant["path"]),
                seed_count=seed_count,
                seed=seed,
                workers=workers,
                threads=1,
            )
            protocol = {
                "added_games_per_arm": added,
                "matchup": name,
                "variant": variant,
                "control": opponent,
                "settings": dataclasses.asdict(settings),
                "backend": backend,
            }
            path = output / f"{added:08d}-{name}.json"
            credits[added][name] = _match(
                path,
                protocol,
                settings,
                evaluate_checkpoints,
                activity_path or output / "activity.log",
            )
            paths.append(path)
    summary = output / ("paired-trajectory.md" if control else "student-trajectory.md")
    with TemporaryDirectory(dir=output) as staging:
        staged = Path(staging) / summary.name
        staged.write_text(_trajectory(credits, student, control, seed=seed))
        staged.replace(summary)
    logger.info("Playing-strength trajectory: %s", summary)
    return paths
