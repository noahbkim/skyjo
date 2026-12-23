"""Compare branch checkpoints after equal amounts of new self-play."""

import dataclasses
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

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


def _checkpoint_records(directory: Path, kind: str):
    with (directory / "artifacts.jsonl").open() as stream:
        checkpoints = [
            record
            for line in stream
            if (record := json.loads(line))["kind"] == "registered"
            and record["artifact_kind"] == kind
        ]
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
    return checkpoints, elapsed, prefit


def _checkpoint_identity(directory, record):
    path = directory / record["path"]
    if runs.file_digest(path) != record["sha256"]:
        raise ValueError(f"Checkpoint digest differs from training record: {path}")
    return {
        "path": str(path),
        "sha256": record["sha256"],
        "progress": record["progress"],
    }


def checkpoint_milestones(
    directory: Path, requested: set[int], *, start_iteration: int | None = None
) -> dict[int, dict]:
    directory = _recorded_run(directory)
    checkpoints, elapsed, prefit = _checkpoint_records(directory, "checkpoint")
    if start_iteration is None:
        (start,) = [r for r in checkpoints if r["metadata"]["role"] == "initial"]
    else:
        start = next(
            (r for r in checkpoints if r["progress"]["iteration"] == start_iteration),
            None,
        )
        if start is None:
            raise ValueError(
                f"Missing historical starting checkpoint CP{start_iteration} in {directory}"
            )
    origin = start["progress"]
    elapsed_origin = elapsed[start["artifact_id"]] if start_iteration is not None else 0
    result = {}
    for record in checkpoints:
        progress = record["progress"]
        added = progress["generated_games"] - origin["generated_games"]
        if added not in requested or added in result:
            continue
        result[added] = {
            **_checkpoint_identity(directory, record),
            "online_optimizer_steps": progress["optimizer_steps"]
            - origin["optimizer_steps"],
            "online_generated_positions": progress["generated_positions"]
            - origin["generated_positions"],
            "branch_elapsed_seconds": elapsed[record["artifact_id"]] - elapsed_origin,
            "prefit": prefit,
        }
        if start_iteration is not None:
            result[added]["historical_start_iteration"] = start_iteration
    if missing := requested - result.keys():
        raise ValueError(
            f"Missing checkpoint(s) at {sorted(missing)} added games in {directory}"
        )
    return result


def _prefit_milestones(directory, requested, initial):
    directory = _recorded_run(directory)
    checkpoints, elapsed, _ = _checkpoint_records(directory, "prefit_checkpoint")
    requested = set(requested) if requested is not None else None
    result = {}
    for record in checkpoints:
        progress = record["progress"]
        step = progress["optimizer_steps"]
        if requested is not None and step not in requested:
            continue
        if (
            step in result
            or not 0 < step < initial["progress"]["optimizer_steps"]
            or progress["iteration"] != 0
            or progress["generated_games"] != 0
        ):
            raise ValueError(f"Invalid intermediate prefit checkpoint at update {step}")
        result[step] = {
            **_checkpoint_identity(directory, record),
            "branch_elapsed_seconds": elapsed[record["artifact_id"]],
        }
    if requested is not None and (missing := requested - result.keys()):
        raise ValueError(f"Missing prefit checkpoint(s) at updates {sorted(missing)}")
    return result


def _verify_historical_origin(anchor, payload, start):
    """A restored initial snapshot can serialize the same parent under a new hash."""
    if anchor["sha256"] == start["sha256"]:
        return
    saved = decode_checkpoint(Path(start["path"]))
    settings = ("players", "model", "auxiliary_objectives")
    weights = payload["model_state_dict"]
    historical_weights = saved["model_state_dict"]
    if (
        payload["progress"] != saved["progress"]
        or any(
            payload["configuration"].get(k) != saved["configuration"].get(k)
            for k in settings
        )
        or weights.keys() != historical_weights.keys()
        or any(
            not torch.equal(value, historical_weights[key])
            for key, value in weights.items()
        )
    ):
        raise ValueError(
            "Frozen parent and historical starting checkpoint must represent the same player and training progress"
        )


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
    credits: dict[int, dict[str, np.ndarray]],
    student,
    control,
    *,
    seed: int,
    historical_start_iteration: int | None = None,
    prefit_results=None,
) -> str:
    """Summarize strength and within-seed change from the post-prefit starting point."""

    def estimate(values):
        low, high = paired_interval(values, seed)
        return f"{100 * values.mean():.1f} [{100 * low:.1f}, {100 * high:.1f}]"

    columns = ["New games per arm"]
    if historical_start_iteration is not None:
        columns.extend(["Student CP", "Historical CP"])
    columns.append("Student vs parent (%)")
    if control:
        columns.extend(["Control vs parent (%)", "Student vs control (%)"])
    if historical_start_iteration is not None:
        columns.append("Student vs previous evaluated student (%)")
    columns.append("Student hours")
    if control:
        columns.append("Control hours")
    lines = [
        "# Warm-start playing strength",
        "",
        (
            "Each matchup uses 512 search iterations, zero action temperature and no root noise. "
            "Ties earn half a win. Brackets give pointwise 95% intervals from 10,000 resamples "
            "of whole swapped-seat pairs, conditional on these trained models."
        ),
        "",
    ]
    if prefit_results:
        source_positions = student[0]["prefit"]["source_positions"]
        lines.extend(
            [
                "## Offline prefit",
                "",
                (
                    f"Each student plays the frozen historical CP{historical_start_iteration} at zero new "
                    f"self-play games. Draws per archived position use all {source_positions:,} source positions. "
                    "The final row uses the post-prefit starting checkpoint from the online comparison."
                ),
                "",
                "| Prefit updates | Draws per archived position | Elapsed minutes | Student vs parent (%) |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for step, (checkpoint, score) in sorted(prefit_results.items()):
            reuse = checkpoint["progress"]["sampled_positions"] / source_positions
            minutes = checkpoint["branch_elapsed_seconds"] / 60
            lines.append(
                f"| {step:,} | {reuse:.3f} | {minutes:.2f} | {estimate(score)} |"
            )
        lines.extend(["", "## Online self-play", ""])
    lines.extend(["| " + " | ".join(columns) + " |", "| ---: " * len(columns) + "|"])
    for added, scores in credits.items():
        cells = [str(added)]
        if historical_start_iteration is not None:
            cells += [
                str(arm[added]["progress"]["iteration"]) for arm in (student, control)
            ]
        cells.append(estimate(scores["student-vs-parent"]))
        if control:
            cells += [
                estimate(scores["control-vs-parent"]),
                estimate(scores["student-vs-control"]),
            ]
        if historical_start_iteration is not None:
            previous = scores.get("student-vs-previous")
            cells.append(estimate(previous) if previous is not None else "—")
        for arm in (student, control) if control else (student,):
            cells.append(f"{arm[added]['branch_elapsed_seconds'] / 3600:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Branch hours run through the saved checkpoint. The student clock includes its replay prefit.",
    ]
    if historical_start_iteration is not None:
        lines.append(
            f"The control uses saved historical checkpoints. Its clock starts at CP{historical_start_iteration}, "
            "the frozen parent. At zero new games its score against itself is exactly 50% by seat symmetry, "
            "and the student’s two columns use the same measured matchup."
        )
    elif control:
        lines.append("The control clock starts after the shared small-model fit.")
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
    milestone = (
        f"{protocol['prefit_optimizer_steps']:,} prefit updates"
        if "prefit_optimizer_steps" in protocol
        else f"{protocol['added_games_per_arm']:,} added games"
    )
    label = f"Faceoff {protocol['matchup']} at {milestone}"
    logger.info("%s (%d evaluation games)", label, 2 * settings.seed_count)
    append_activity(activity_path, f"{label} started | {2 * settings.seed_count} games")
    report = evaluate_checkpoints(
        settings, capture_dir=path.with_name(f"{path.stem}-replay")
    ).to_dict()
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
    historical_start_iteration: int | None = None,
    prefit_steps: list[int] | None = None,
) -> list[Path]:
    """Write one reusable report with raw full games for each prescribed matchup."""
    requested = set(added_games)
    if not requested or min(requested) < 0:
        raise ValueError("Specify at least one nonnegative added-game milestone")
    historical = historical_start_iteration is not None
    if historical and control_run is None:
        raise ValueError(
            "A historical starting iteration requires the recorded control run"
        )
    if prefit_steps and not historical:
        raise ValueError(
            "Prefit checkpoint matches require a frozen historical baseline"
        )
    needed = requested | {0} if historical else requested
    student = checkpoint_milestones(student_run, needed)
    control = (
        checkpoint_milestones(
            control_run, needed, start_iteration=historical_start_iteration
        )
        if control_run is not None
        else {}
    )
    parent = parent.resolve()
    payload = decode_checkpoint(parent)
    anchor = {
        "path": str(parent),
        "sha256": runs.file_digest(parent),
        "progress": payload["progress"],
    }
    if historical:
        _verify_historical_origin(anchor, payload, control[0])
        for added in requested:
            online_iterations = (
                student[added]["progress"]["iteration"]
                - student[0]["progress"]["iteration"]
            )
            if (
                control[added]["progress"]["iteration"] - historical_start_iteration
                != online_iterations
            ):
                raise ValueError(f"Unequal generation counts at {added} added games")
    prefit = (
        _prefit_milestones(student_run, prefit_steps, student[0]) if historical else {}
    )
    if prefit:
        requested.add(0)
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

    def play_match(filename, name, variant, opponent, added, **milestone):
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
            **milestone,
        }
        path = output / filename
        score = _match(
            path,
            protocol,
            settings,
            evaluate_checkpoints,
            activity_path or output / "activity.log",
        )
        paths.append(path)
        return score

    prefit_results = {}
    for step, checkpoint in sorted(prefit.items()):
        score = play_match(
            f"prefit-{step:08d}-student-vs-parent.json",
            "student-vs-parent",
            checkpoint,
            anchor,
            0,
            prefit_optimizer_steps=step,
        )
        prefit_results[step] = checkpoint, score

    credits = {}
    previous_added = None
    for added in sorted(requested):
        credits[added] = {}
        matchups = [("student-vs-parent", student[added], anchor)]
        if control and not (historical and added == 0):
            matchups += [
                ("control-vs-parent", control[added], anchor),
                ("student-vs-control", student[added], control[added]),
            ]
        for name, variant, opponent in matchups:
            credits[added][name] = play_match(
                f"{added:08d}-{name}.json", name, variant, opponent, added
            )
        if historical and previous_added is not None:
            credits[added]["student-vs-previous"] = play_match(
                f"{added:08d}-student-vs-student-at-{previous_added:08d}.json",
                "student-vs-previous",
                student[added],
                student[previous_added],
                added,
                previous_added_games=previous_added,
            )
        previous_added = added
        if historical and added == 0:
            credits[0]["student-vs-control"] = credits[0]["student-vs-parent"]
            credits[0]["control-vs-parent"] = np.full(seed_count, 0.5)
            if prefit:
                end_step = student[0]["progress"]["optimizer_steps"]
                prefit_results[end_step] = student[0], credits[0]["student-vs-parent"]
    mode = "paired" if control else "student"
    if historical:
        mode = "historical"
    summary = output / f"{mode}-trajectory.md"
    with TemporaryDirectory(dir=output) as staging:
        staged = Path(staging) / summary.name
        staged.write_text(
            _trajectory(
                credits,
                student,
                control,
                seed=seed,
                historical_start_iteration=historical_start_iteration,
                prefit_results=prefit_results,
            )
        )
        staged.replace(summary)
    logger.info("Playing-strength trajectory: %s", summary)
    return paths
