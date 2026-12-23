"""Replay-warmed student training with historical or newly trained controls."""

import contextlib
import copy
import fcntl
import json
import shutil
from pathlib import Path

from skyjo.experiments import archived_replay, runs, selfplay_training
from skyjo.experiments.activity import append_activity

CP37_RUN = Path(
    ".runs/native-cp26-final-20261123/training/"
    "20261123T141717Z-rich-board-native-search512-cp26-final20hours-9e5184f113"
)
TARGETS = Path(".runs/native-cp37-faceoffs-20261124/final-targets.json")
EVALUATION_PAIRS = 64
CP26 = 26
CP37 = 37
# Tseng et al.'s 4-to-8-block Go prefit sampled 92M positions from 24.9M rows.
CP26_PREFIT_PRESENTATIONS_PER_POSITION = 92_000_000 / 24_900_000
RECIPE_SHA256 = "5a1d93da5db88d7183e22a6bb1a5c9e35ef263bd60090cb3faa36544ff3e7560"


def _read(path):
    return json.loads(path.read_text())


def _verify(path, digest):
    if runs.file_digest(path) != digest:
        raise ValueError(f"Source digest changed: {path}")


def teacher_inputs(repository: Path) -> tuple[Path, dict, dict]:
    directory = repository / CP37_RUN
    checkpoint = directory / "checkpoints/checkpoint_000037.pth"
    replay = directory / "data/replay"
    receipt = repository / TARGETS
    if not receipt.is_file():
        raise FileNotFoundError(
            f"Missing the frozen CP37 experiment receipt at {receipt}. "
            f"Restore it along with {checkpoint}, {replay} and "
            f"{directory / 'resolved-config.json'} from the archived teacher run."
        )
    _verify(receipt, "667149d625b12b015aa02bf989ad82f80789559cda2bbdb3572984afe0281f42")
    targets = _read(receipt)
    _verify(checkpoint, targets["checkpoint_sha256"])
    _verify(replay / "manifest.json", targets["file_sha256"]["manifest.json"])
    recipe = directory / "resolved-config.json"
    _verify(recipe, RECIPE_SHA256)
    return checkpoint, _read(recipe), targets


def stage_config(
    recipe: dict,
    stage: str,
    source_checkpoint: Path,
    *,
    iterations: int,
    prefit_steps: int = 0,
    initial_replay: tuple[Path, str] | None = None,
    behavior_probes: bool = False,
) -> dict:
    config = copy.deepcopy(recipe)
    if behavior_probes:
        config.setdefault("validation", {})["behavior_probes"] = True
    if initial_replay is None:
        replay = source_checkpoint.parents[1] / "data/replay"
        dataset_id = _read(replay / "manifest.json")["dataset_id"]
    else:
        replay, dataset_id = initial_replay
    config.update(
        name=f"cp37-warm-start-{stage}",
        description={
            "shared": "Continue CP37 for one generation to produce the shared replay.",
            "student": "Fit a fresh 204k student on shared replay, then generate its own games.",
            "control": "Continue the 99k learner from the shared generation.",
        }[stage],
        tags=["cp37-warm-start", stage],
        notes="",
        initial_checkpoint=None if stage == "student" else str(source_checkpoint),
    )
    config["budget"].update(iterations=iterations, max_seconds=0, checkpoint_interval=1)
    config["replay"].update(
        initial_dataset=str(replay),
        dataset_id=dataset_id,
    )
    if stage == "student":
        if prefit_steps < 1:
            raise ValueError("The student requires a completed teacher fit")
        config["model"].update(
            embedding_dimensions=48, global_state_embedding_dimensions=96
        )
        config["training"]["prefit_steps"] = prefit_steps
    return config


def _run_stage(repository, output, stage, config, *, allow_dirty, archived_input=None):
    """Reuse a completed matching run. A failed invocation retains its artifacts."""
    stage_dir = output / stage
    completed = []
    for path in sorted(stage_dir.glob("*/run.json")):
        run = _read(path)
        if run["status"] == "running":
            raise RuntimeError(
                f"Inspect unfinished {stage} run at {path.parent}. If its process has "
                "exited, move that run directory outside the stage directory and retry."
            )
        if run["status"] == "completed":
            completed.append(path.parent)
    if len(completed) > 1:
        raise ValueError(f"Multiple completed {stage} runs in {stage_dir}")
    if completed:
        directory = completed[0]
        if _read(directory / "input-config.json") != config:
            raise ValueError(
                f"Completed {stage} recipe differs. Choose a new output directory."
            )
        result = _read(directory / "result.json")
        if Path(result["path"]) != directory or result["run_id"] != directory.name:
            raise ValueError(f"Saved result belongs to a different run: {directory}")
        return result

    replay = Path(config["replay"]["initial_dataset"])
    bank_bytes = (
        archived_input["source_bytes"]
        if archived_input is not None
        else sum(path.stat().st_size for path in replay.rglob("*.npy"))
    )
    if shutil.disk_usage(output).free < 2 * bank_bytes + 3 * 1024**3:
        raise OSError(
            f"Insufficient space for {stage} replay and atomic save in {output}"
        )
    config_path = output / f"{stage}.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    with contextlib.ExitStack() as inputs:
        if archived_input is not None:
            restored = inputs.enter_context(
                archived_replay.staged_cp26(repository, output)
            )
            if restored != replay:
                raise ValueError(
                    "Restored replay path differs from student configuration"
                )
        return selfplay_training.launch(
            config_path,
            stage_dir,
            repository=repository,
            allow_dirty=allow_dirty,
            activity_path=output / "activity.log",
            release_initial_dataset=inputs.close
            if archived_input is not None
            else None,
        ).to_dict()


def shared_boundary(
    result: dict, teacher_checkpoint: Path, games: int
) -> tuple[Path, int]:
    """Bind both arms to the completed fit and the replay generated immediately before it."""
    directory = Path(result["path"])
    progress = result["progress"]
    final = Path(result["checkpoint"]["absolute_path"])
    manifest = _read(directory / "data/replay/manifest.json")
    metadata = manifest["generation_metadata"]
    batch = metadata["latest_generated_batch"]
    records = [
        json.loads(line)
        for line in (directory / "artifacts.jsonl").read_text().splitlines()
    ]
    checkpoint_record = next(
        r
        for r in records
        if r.get("artifact_id") == result["checkpoint"]["artifact_id"]
        and r["kind"] == "registered"
    )
    latest_replay = next(
        r for r in reversed(records) if r.get("artifact_kind") == "replay_data"
    )
    if (
        progress["additional_iterations"] != 1
        or progress["additional_generated_games"] != games
        or batch["game_count"] != games
        or batch["run_id"] != result["run_id"]
        or batch["generation_iteration"] != progress["iteration"]
        or batch["checkpoint_path"]
        != str(directory / "checkpoints/checkpoint_000000.pth")
        or _read(directory / "input-config.json")["initial_checkpoint"]
        != str(teacher_checkpoint)
        or latest_replay["metadata"]["manifest"] != manifest
        or directory / checkpoint_record["path"] != final
    ):
        raise ValueError(
            "Shared checkpoint and replay do not describe the same teacher generation"
        )
    _verify(final, checkpoint_record["sha256"])
    return final, progress["additional_optimizer_steps"]


def _costs(shared, arms):
    timings = shared["timings"]
    shared_seconds = timings["time/run_seconds"]
    small_fit = timings["time/training_seconds"]
    costs = {}
    for name, result in arms.items():
        branch_seconds = result["timings"]["time/run_seconds"]
        costs[name] = {
            "online_generated_games": result["progress"].get(
                "additional_generated_games", result["progress"]["generated_games"]
            ),
            "branch_elapsed_seconds": branch_seconds,
            "first_fit_seconds": small_fit
            if name == "control"
            else result["timings"]["time/prefit_seconds"],
            "attributed_seconds_from_cp37": shared_seconds
            + branch_seconds
            - (small_fit if name == "student" else 0),
        }
    return {
        "shared_run": shared["path"],
        "shared_teacher_games": shared["progress"]["additional_generated_games"],
        "shared_generated_positions": shared["progress"][
            "additional_generated_positions"
        ],
        "first_fit_steps_per_arm": shared["progress"]["additional_optimizer_steps"],
        "shared_elapsed_seconds": shared_seconds,
        "shared_generation_seconds": timings["time/generation_seconds"],
        "small_model_first_fit_seconds": small_fit,
        "arms": costs,
    }


def native_backend() -> dict:
    """Load the backend built for this checkout and verify the live Python contracts."""
    from native_backend.poc.backend import native
    from native_backend.poc.compatibility import require_reference_contract

    require_reference_contract("search")
    require_reference_contract("model")
    return {
        "path": str(Path(native.__file__).resolve().parents[1]),
        "source_sha256": native.source_digest,
    }


@contextlib.contextmanager
def _study(output, plan):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = output / "plan.json"
        if plan_path.exists() and _read(plan_path) != plan:
            raise ValueError("Experiment plan differs. Choose a new output directory.")
        runs._atomic_json(plan_path, plan)
        yield


def _historical_inputs(repository: Path, iterations: int):
    from skyjo.experiments.warm_start_comparison import checkpoint_milestones

    directory = repository / CP37_RUN
    config = directory / "resolved-config.json"
    _verify(config, RECIPE_SHA256)
    _verify(
        directory / "artifacts.jsonl",
        "264d314cd75fd8fe010480eb5e3d186676565b51e3a2e38a6698bf94d584693d",
    )
    recipe = _read(config)
    archive = archived_replay.inspect_cp26(repository)
    if recipe["replay"]["dataset_id"] != archive["dataset_id"]:
        raise ValueError(
            "Archived bank differs from the starting replay of the historical run"
        )
    games = recipe["selfplay"]["games_per_iteration"]
    generations = {0, 1, 3, 5, 8, iterations}
    milestones = {g * games for g in generations if g <= iterations}
    controls = checkpoint_milestones(directory, milestones, start_iteration=CP26)
    for added, info in controls.items():
        progress = info["progress"]
        if (
            progress["generated_games"] != CP26 * games + added
            or progress["iteration"] != CP26 + added // games
        ):
            raise ValueError("Historical checkpoint has unexpected games or generation")
    return recipe, archive, controls


def historical_experiment(
    repository: Path,
    output: Path,
    *,
    iterations: int = 11,
    preview: bool = False,
    allow_dirty: bool = False,
    behavior_probes: bool = False,
):
    """Warm-start from the CP26 fitting bank and compare to saved 99k checkpoints."""
    if not 1 <= iterations <= CP37 - CP26:
        raise ValueError("Historical comparison supports 1–11 generations from CP26")
    repository, output = repository.resolve(), output.resolve()
    recipe, archive, controls = _historical_inputs(repository, iterations)
    milestones = sorted(controls)
    parent = Path(controls[0]["path"])
    history = parent.parents[1]
    batch_size = recipe["training"]["batch_size"]
    positions = archive["position_count"]
    batches_per_archive = positions / batch_size
    steps = round(batches_per_archive * CP26_PREFIT_PRESENTATIONS_PER_POSITION)
    draws = steps * batch_size
    prefit_checkpoint_steps = [
        round(0.5 * batches_per_archive),
        round(batches_per_archive),
        27_393,  # Original prefit budget matching the CP26 teacher fit.
        round(2.5 * batches_per_archive),
    ]
    online_milestones = len(milestones) - 1
    matchup_counts = {
        "prefit_student_vs_cp26_including_endpoint": len(prefit_checkpoint_steps) + 1,
        "online_student_vs_cp26": online_milestones,
        "online_historical_vs_cp26": online_milestones,
        "online_student_vs_matched_historical": online_milestones,
        "online_student_vs_previous_evaluated_student": online_milestones,
    }
    plan = {
        "student_parameters": 204_156,
        "historical_control_parameters": 99_484,
        "replay_at_cp26": archive,
        "student_prefit_steps": steps,
        "student_prefit_position_draws": draws,
        "student_prefit_presentations_per_position": draws / positions,
        "prefit_checkpoint_steps": prefit_checkpoint_steps,
        "games_per_generation": recipe["selfplay"]["games_per_iteration"],
        "student_online_generations": iterations,
        "student_online_games": milestones[-1],
        "new_99k_training_games": 0,
        "milestones": [
            {
                "added_games": added,
                "historical_cp": controls[added]["progress"]["iteration"],
                "historical_games": controls[added]["progress"]["generated_games"],
                "checkpoint": controls[added]["path"],
                "sha256": controls[added]["sha256"],
            }
            for added in milestones
        ],
        "evaluation_games_per_matchup": 2 * EVALUATION_PAIRS,
        "evaluation_matchup_counts": matchup_counts,
        "evaluation_total_games": sum(matchup_counts.values()) * 2 * EVALUATION_PAIRS,
        "native_backend": native_backend(),
        "output": str(output),
    }
    if behavior_probes:
        plan["behavior_probes"] = True
    if preview:
        return plan

    from native_backend.poc.training import native_actors
    from skyjo.experiments.warm_start_comparison import compare_milestones

    if output.is_relative_to(history) or output.is_relative_to(
        Path(archive["archive"]).parent
    ):
        raise ValueError("Choose an output outside the preserved historical inputs")
    with _study(output, plan):
        config = stage_config(
            recipe,
            "student",
            parent,
            iterations=iterations,
            prefit_steps=steps,
            initial_replay=(output / "inputs/cp26-replay", archive["dataset_id"]),
            behavior_probes=behavior_probes,
        )
        config["training"]["prefit_checkpoint_steps"] = prefit_checkpoint_steps
        config.update(
            name="historical-cp26-warm-start-student",
            tags=["cp26-warm-start", "student"],
            description="Fit on archived CP26 replay, then train the 204k student online.",
        )
        with native_actors("native"):
            student = _run_stage(
                repository,
                output,
                "student",
                config,
                allow_dirty=allow_dirty,
                archived_input=archive,
            )
        if (
            student["progress"]["generated_games"] != milestones[-1]
            or student["progress"]["iteration"] != iterations
        ):
            raise ValueError(
                "Student stopped short of the planned historical comparison"
            )
        costs = {
            "student_prefit_steps": steps,
            "student_prefit_seconds": student["timings"]["time/prefit_seconds"],
            "historical_cp26_fit_seconds": archive["training_seconds"],
            "student_elapsed_seconds_including_prefit": student["timings"][
                "time/run_seconds"
            ],
            "historical_online_seconds_after_cp26": controls[milestones[-1]][
                "branch_elapsed_seconds"
            ],
        }
        runs._atomic_json(output / "historical-costs.json", costs)
        reports = output / "comparison"
        compare_milestones(
            student_run=Path(student["path"]),
            control_run=history,
            parent=parent,
            historical_start_iteration=CP26,
            added_games=milestones,
            prefit_steps=prefit_checkpoint_steps,
            output=reports,
            backend="native",
            seed_count=EVALUATION_PAIRS,
            activity_path=output / "activity.log",
        )
        append_activity(
            output / "activity.log", "Historical warm-start comparison complete"
        )
        return {
            **plan,
            "student_run": student["path"],
            "costs": costs,
            "summary": reports / "historical-trajectory.md",
        }


def experiment(
    repository: Path,
    output: Path,
    mode: str,
    *,
    iterations: int | None,
    allow_dirty: bool,
    behavior_probes: bool = False,
):
    if mode in {"plan", "historical"}:
        return historical_experiment(
            repository,
            output,
            iterations=11 if iterations is None else iterations,
            preview=mode == "plan",
            allow_dirty=allow_dirty,
            behavior_probes=behavior_probes,
        )
    repository, output = repository.resolve(), output.resolve()
    iterations = 4 if iterations is None else iterations
    if mode not in {"cp37-plan", "student", "paired"} or iterations < 1:
        raise ValueError(
            "Use plan or historical, or cp37-plan, student or paired for the CP37 recipe"
        )
    teacher, recipe, targets = teacher_inputs(repository)
    backend = native_backend()
    games = recipe["selfplay"]["games_per_iteration"]
    milestones = sorted({0, (iterations // 2) * games, iterations * games})
    plan = {
        "teacher_checkpoint": str(teacher),
        "teacher_sha256": targets["checkpoint_sha256"],
        "parent_replay_id": targets["replay_dataset_id"],
        "model_parameters": {"teacher_and_control": 99_484, "student": 204_156},
        "shared_teacher_games": games,
        "student_prefit_steps": "Match the shared 99k fit's actual optimizer steps",
        "online_games_per_arm": iterations * games,
        "comparison_at_added_games": milestones,
        "evaluation_games_per_matchup": 2 * EVALUATION_PAIRS,
        "native_backend": backend,
        "output": str(output),
    }
    if behavior_probes:
        plan["behavior_probes"] = True
    if mode == "cp37-plan":
        return plan

    from native_backend.poc.training import native_actors
    from skyjo.experiments.warm_start_comparison import compare_milestones

    if output.is_relative_to(teacher.parents[1]):
        raise ValueError(
            "Choose an experiment output outside the preserved teacher run"
        )
    with _study(output, plan):
        source = teacher.parents[1] / "data/replay"
        for name, digest in targets["file_sha256"].items():
            _verify(source / name, digest)
        with native_actors("native"):
            shared = _run_stage(
                repository,
                output,
                "shared",
                stage_config(
                    recipe,
                    "shared",
                    teacher,
                    iterations=1,
                    behavior_probes=behavior_probes,
                ),
                allow_dirty=allow_dirty,
            )
            boundary, steps = shared_boundary(shared, teacher, games)
            arms = {}
            stages = ("student", "control") if mode == "paired" else ("student",)
            for stage in stages:
                config = stage_config(
                    recipe,
                    stage,
                    boundary,
                    iterations=iterations,
                    prefit_steps=steps,
                    behavior_probes=behavior_probes,
                )
                arms[stage] = _run_stage(
                    repository, output, stage, config, allow_dirty=allow_dirty
                )
        costs = output / f"{mode}-costs.json"
        runs._atomic_json(costs, _costs(shared, arms))
        paths = {name: Path(result["path"]) for name, result in arms.items()}
        comparisons = output / "comparison"
        results = compare_milestones(
            student_run=paths["student"],
            control_run=paths.get("control"),
            parent=teacher,
            added_games=milestones,
            output=comparisons,
            activity_path=output / "activity.log",
            backend="native",
            seed_count=EVALUATION_PAIRS,
        )
        append_activity(
            output / "activity.log", f"Warm-start {mode} experiment complete"
        )
        return {
            **plan,
            "shared_run": shared["path"],
            "arms": paths,
            "costs": costs,
            "summary": comparisons / f"{mode}-trajectory.md",
            "comparison": results,
        }
