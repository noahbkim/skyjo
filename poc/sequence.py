"""Time-budgeted CP15 continuation, component screens and paired search faceoffs."""

import dataclasses
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from skyjo.experiments.contestants import ContestantConfig
from skyjo.simulation.jobs import derive_game_seed

from . import evaluation, evaluation_reference, strength_reference
from .continuation_audit import digest, write


def match_schedule(final_iteration):
    """Fixed checkpoint spacing and anchors, independent of game outcomes."""
    if final_iteration < 17:
        raise ValueError("The continuation must reach at least CP17")
    milestones = list(range(17, final_iteration + 1, 4))
    if milestones[-1] != final_iteration:
        milestones.append(final_iteration)
    matches, previous = [], 15
    for iteration in milestones:
        variant = f"cp{iteration}"
        for control in (f"cp{previous}", f"cp{iteration - 1}", "old29"):
            match = {"variant": variant, "control": control}
            if match not in matches:
                matches.append(match)
        previous = iteration
    final_anchor = {"variant": f"cp{final_iteration}", "control": "cp15"}
    if final_anchor not in matches:
        matches.append(final_anchor)
    return matches


def verify_sources(plan):
    for path, expected in plan["source_sha256"].items():
        if digest(path) != expected:
            raise RuntimeError(f"Frozen execution input changed: {path}")


def invoke(command, log):
    with Path(log).open("xb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def prepare_trajectory(root, pilot, run):
    # Historical reports stay in place; the copied fitter reads these immutable aliases.
    for suite in (
        "search-faceoffs-20261119",
        "strength-faceoffs-20261121",
        "strength-faceoffs-20261122",
    ):
        (root / suite).symlink_to(pilot / suite, target_is_directory=True)
    output = root / "trajectory-comparison"
    output.mkdir()
    curves = json.loads(
        (pilot / "trajectory-comparison-20261122/review/comparison.json").read_text()
    )
    current = curves["series"]["Current"]
    hours = current["checkpoints"][-1]["iteration_hours"]
    trajectory = run / "trajectory.jsonl"
    rows = [json.loads(line) for line in trajectory.read_text().splitlines()]
    rows = [r for r in rows if r["kind"] == "iteration_completed"]
    iterations = [r["progress"]["iteration"] for r in rows]
    if not iterations or iterations != list(range(16, iterations[-1] + 1)):
        raise RuntimeError("Expected contiguous completed iterations after CP15")
    final = iterations[-1]
    if final < 17:
        raise RuntimeError("Continuation ended before CP17")
    for row in rows:
        p, m = row["progress"], row["metrics"]
        actor = current["checkpoints"][-1]
        if actor["checkpoint"] != p["iteration"] - 1:
            raise RuntimeError("Trajectory actor/checkpoint mismatch")
        hours += m["time/iteration_seconds"] / 3600
        current["checkpoints"].append(
            {
                "checkpoint": p["iteration"],
                "games": p["generated_games"],
                "positions": p["generated_positions"],
                "updates": p["optimizer_steps"],
                "iteration_hours": hours,
            }
        )
        current["selfplay"].append(
            {
                "generator": p["iteration"] - 1,
                "generation": p["iteration"],
                "points": m["round/score/mean"],
                "turns": m["round/turns/mean"],
                "no_progress": m["round/no_progress_rate"],
                "rounds": m["round/count"],
                "source": str(trajectory),
                "generator_progress": actor,
            }
        )
    curves["sources"][str(trajectory)] = digest(trajectory)
    curves["scope"] = (
        f"Current through CP{final}/CP{final - 1} actor; native actors from generation16. Historical through CP29. Single training seed; backend changed."
    )
    write(output / "comparison.json", curves)
    return output


def prepare_faceoffs(root, run, plan):
    resolved = json.loads((run / "resolved-config.json").read_text())
    options = dict(
        resolved["search"], action_softmax_temperature=0.0, dirichlet_epsilon=0.0
    )
    prototype = ContestantConfig.from_search_settings(options)
    if prototype.iterations != 512:
        raise RuntimeError("Expected 512-traversal evaluations")
    final = json.loads((run / "result.json").read_text())["progress"]["iteration"]
    matches = match_schedule(final)
    paths = {
        name: run / f"checkpoints/checkpoint_{int(name[2:]):06d}.pth"
        for match in matches
        for name in match.values()
        if name.startswith("cp") and name != "cp15"
    } | {
        "cp15": Path(resolved["initial_checkpoint"]),
        "old29": Path(plan["historical_checkpoint"]),
    }
    models = {
        key: {"path": str(path), "sha256": digest(path)} for key, path in paths.items()
    }
    face = root / "native-strength-faceoffs"
    face.mkdir()
    write(face / "models.json", models)
    block_seeds, seen, candidate = [], set(), 2026112302
    while len(block_seeds) < 512:
        seeds = {derive_game_seed(candidate, i, 0x4556414C) for i in range(64)}
        if len(seeds) == 64 and not seen.intersection(seeds):
            block_seeds.append(candidate)
            seen.update(seeds)
        candidate += 1
    protocol = {
        "final_iteration": final,
        "matches": matches,
        "models": models,
        "settings": dataclasses.asdict(prototype),
        "workers": 8,
        "threads": 1,
        "seed": 2026112302,
        "block_seeds": block_seeds,
        "games_per_match_per_block": 128,
        "initial_games_per_match": 128,
        "expand_within_window": plan["expand_faceoffs"],
        "sequence_deadline": plan["target_finish"],
        "backend": "native-all",
        "schedule": "CP17, every fourth checkpoint thereafter, and the final checkpoint each face the previous milestone, their preceding checkpoint and old29. Final also faces CP15. Deduplicated fixed schedule; 64 whole seat pairs per match/block. Same fresh seeds across matches, disjoint blocks. No outcome-adaptive selection.",
        "stopping": "Finish at least one complete round-robin. Then start another only if 1.25 times the slowest completed round-robin fits before the overall deadline minus five minutes. Finish each started round-robin; soft time limit.",
        "interpretation": "Same 512-traversal PUCT algorithm and model weights; native floating-point rounding may change trajectories. Prior historical-suite backend differs; interpret combined ratings with that caveat.",
        "source_sha256": plan["source_sha256"],
    }
    write(face / "protocol.json", protocol)
    return face, prototype, models, protocol


def aggregate(face, protocol, blocks, started, reason):
    matches = []
    for match in protocol["matches"]:
        variant, opponent = match["variant"], match["control"]
        games, completed = [], []
        for block in range(blocks):
            path = face / f"{variant}-vs-{opponent}" / f"batch-{block:04d}"
            if not (path / "summary.json").exists():
                continue
            record = json.loads((path / "summary.json").read_text())
            if len(record["games"]) != 128:
                raise RuntimeError("Incomplete faceoff batch")
            completed.append(str(path))
            for game in record["games"]:
                games.append(
                    dict(
                        game,
                        local_seed_index=game["seed_index"],
                        seed_index=block * 64 + game["seed_index"],
                        block=block,
                    )
                )
        if not games:
            continue
        if len({g["seed"] for g in games}) != len(games) // 2:
            raise RuntimeError("Evaluation seed collision")
        paired = evaluation_reference.paired_summary(games, seed=protocol["seed"])
        record = {
            "variant": variant,
            "control": opponent,
            "games": games,
            "completed_batches": completed,
            "excluded_partial_batches": [],
            "paired": paired,
            "round_behavior": evaluation_reference.summarize_round_behavior(games),
        }
        write(face / f"{variant}-vs-{opponent}" / "summary.json", record)
        matches.append({key: value for key, value in record.items() if key != "games"})
    report = {
        "status": "completed" if reason != "running" else "running",
        "reason": reason,
        "matches": matches,
        "elapsed_seconds": time.monotonic() - started,
        "backend": "native-all",
    }
    write(face / "summary.json", report)
    return report


def fit_trajectory(root, output):
    report = strength_reference.analyze(root)
    report["limitations"].append(
        "Native search/inference began at generation16 and in this evaluation suite. Same algorithm, small float32 differences; earlier suites used Python/PyTorch. Wall-time efficiency has an implementation discontinuity."
    )
    write(output / "strength-ratings.json", report)
    # Also retain direct paired comparisons; the graph is a descriptive model.
    write(
        output / "backend-transition.json",
        {
            "first_native_training_iteration": 16,
            "first_native_evaluation_suite": str(root / "native-strength-faceoffs"),
            "audit": str(root / "search-audit.json"),
            "caution": "Native and original backends are algorithmically matched, not bitwise trajectory-equivalent.",
        },
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = json.loads((output / "comparison.json").read_text())
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for name, series in curves["series"].items():
        rows = series["selfplay"]
        x = [r["generator_progress"]["games"] / 1000 for r in rows]
        for axis, key, label, scale in zip(
            axes,
            ("points", "turns", "no_progress"),
            (
                "Charged points / player / round",
                "Turns / round",
                "No-progress endings (%)",
            ),
            (1, 1, 100),
            strict=True,
        ):
            axis.plot(x, [scale * r[key] for r in rows], ".-", label=name)
            axis.set(xlabel="Actor's prior training games (thousands)", ylabel=label)
            axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    final_actor = curves["series"]["Current"]["selfplay"][-1]["generator"]
    figure.suptitle(
        f"Self-play behavior through CP{final_actor} actor; descriptive, not a strength measure"
    )
    figure.text(
        0.02,
        0.02,
        "Native actors begin at 30,720 prior games. Data distributions and implementations differ; no matched efficiency claim.",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.94))
    for suffix in ("png", "svg"):
        figure.savefig(output / f"selfplay-trajectories.{suffix}", dpi=170)
    plt.close(figure)


def sequence(root):
    root = Path(root).resolve()
    plan = json.loads((root / "plan.json").read_text())
    started = time.monotonic()
    deadline = datetime.fromisoformat(plan["target_finish"])
    pilot = Path(plan["pilot"])
    workspace = Path(__file__).resolve().parents[1]

    def status(phase, **details):
        write(
            root / "sequence-status.json",
            {
                "status": phase,
                "updated_at": datetime.now(UTC).isoformat(),
                "elapsed_seconds": time.monotonic() - started,
                **details,
            },
        )

    try:
        verify_sources(plan)
        status("training")
        invoke(
            [
                sys.executable,
                str(workspace / "run_native_training.py"),
                str(root / "config.toml"),
                str(root / "training"),
                str(root),
            ],
            root / "training-console.log",
        )
        runs = list((root / "training").glob("*/result.json"))
        if len(runs) != 1:
            raise RuntimeError("Missing or ambiguous training result")
        run = runs[0].parent
        result = json.loads(runs[0].read_text())
        final = result["progress"]["iteration"]
        if final < 17 or result["progress"]["generated_games"] != 30720 + 2048 * (
            final - 15
        ):
            raise RuntimeError(
                "Training did not complete the expected continuation generations"
            )
        if not json.loads((root / "restore-verification.json").read_text())["passed"]:
            raise RuntimeError("Restoration gate did not pass")
        verify_sources(plan)
        status("cheap_validations", run=str(run))
        previous = Path(plan["parent_checkpoint"]).with_name("checkpoint_000014.pth")
        invoke(
            [
                sys.executable,
                str(pilot / "continuation-20261122/watch_gameplay_parallel.py"),
                str(run),
                str(pilot / "source/src"),
                "--output",
                str(root / "gameplay-512"),
                "--policy-pairs",
                "256",
                "--value-pairs",
                "128",
                "--workers",
                "8",
                "--initial-previous",
                str(previous),
                "--seed",
                "2026112210",
                "--once",
            ],
            root / "observer-console.log",
        )
        if (
            json.loads((root / "gameplay-512/status.json").read_text())["status"]
            != "finished"
        ):
            raise RuntimeError("Cheap validation did not finish")
        output = prepare_trajectory(root, pilot, run)
        face, prototype, models, protocol = prepare_faceoffs(root, run, plan)
        face_started, cycles, blocks = time.monotonic(), [], 0
        while blocks < len(protocol["block_seeds"]):
            remaining = (deadline - datetime.now(UTC)).total_seconds()
            if blocks and (
                not plan["expand_faceoffs"] or remaining < 1.25 * max(cycles) + 300
            ):
                break
            cycle_started = time.monotonic()
            for match_spec in protocol["matches"]:
                variant, opponent = match_spec["variant"], match_spec["control"]
                verify_sources(plan)
                for model in models.values():
                    if digest(model["path"]) != model["sha256"]:
                        raise RuntimeError("Frozen faceoff checkpoint changed")
                path = face / f"{variant}-vs-{opponent}" / f"batch-{blocks:04d}"
                path.mkdir(parents=True)
                configs = {
                    role: dataclasses.replace(
                        prototype, checkpoint=models[name]["path"]
                    )
                    for role, name in (("control", opponent), ("variant", variant))
                }
                settings = evaluation.EvaluationConfig(
                    **configs,
                    seed_count=64,
                    seed=protocol["block_seeds"][blocks],
                    workers=8,
                    threads=1,
                )
                write(
                    path / "protocol.json",
                    {"settings": dataclasses.asdict(settings), "backend": "native-all"},
                )
                status(
                    "faceoffs",
                    run=str(run),
                    variant=variant,
                    opponent=opponent,
                    block=blocks,
                    completed_games_per_match=blocks * 128,
                )
                with (path / "games.jsonl").open("x", buffering=1) as stream:

                    def record(game):
                        stream.write(json.dumps(game, allow_nan=False) + "\n")

                    match = evaluation.evaluate_checkpoints(settings, on_game=record)
                evaluation_reference.paired_summary(match.games)
                write(path / "summary.json", match.to_dict())
                aggregate(face, protocol, blocks + 1, face_started, "running")
            blocks += 1
            cycles.append(time.monotonic() - cycle_started)
            # Save an immediately usable trajectory after the requested 128/match.
            if blocks == 1:
                requested = aggregate(
                    face,
                    protocol,
                    blocks,
                    face_started,
                    "initial_requested_games_complete",
                )
                write(face / "requested-summary.json", requested)
                fit_trajectory(root, output)
        verify_sources(plan)
        aggregate(
            face,
            protocol,
            blocks,
            face_started,
            "time_window_complete"
            if plan["expand_faceoffs"]
            else "requested_games_complete",
        )
        fit_trajectory(root, output)
        write(
            face / "status.json",
            {
                "status": "completed",
                "blocks_per_match": blocks,
                "games_per_match": blocks * 128,
            },
        )
        status(
            "completed",
            run=str(run),
            final_iteration=final,
            games_per_match=blocks * 128,
            faceoffs=str(face / "summary.json"),
            trajectory=str(output / "strength-ratings.json"),
        )
    except BaseException as error:
        status("error", error_type=type(error).__name__, error=str(error))
        raise
