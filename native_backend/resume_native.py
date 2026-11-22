"""Status: experimental
Purpose: Launch one audited time-budgeted CP15 continuation and evaluation sequence.
Promote when: This explicit backend is ready for maintained experiment orchestration.
"""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import typer

from poc.continuation_audit import digest, write

app = typer.Typer(add_completion=False)


@app.command()
def launch(root: Path, pilot: Path, hours: float = 24.0, expand_faceoffs: bool = True):
    root, pilot = root.resolve(), pilot.resolve()
    workspace = Path(__file__).resolve().parent
    if (root / "launch.json").exists():
        raise FileExistsError(
            "Launch already recorded; inspect processes before any retry"
        )
    if hours <= 0:
        raise ValueError("hours must be positive")
    for name in (
        "preflight.json",
        "faceoff-audit.json",
        "analysis-audit.json",
        "validation.json",
    ):
        if not json.loads((root / name).read_text())["passed"]:
            raise RuntimeError(f"Audit did not pass: {name}")
    preflight = json.loads((root / "preflight.json").read_text())
    audit = json.loads((root / "search-audit.json").read_text())
    if len(audit) != 3 or any(
        r["comparisons"]["native-eager"]["exact_policies"] != r["roots"] for r in audit
    ):
        raise RuntimeError("Search algorithm equivalence audit did not pass")
    if any(
        r["comparisons"]["native-all"]["greedy_matches"] != r["roots"] for r in audit
    ):
        raise RuntimeError("Native inference changed audited greedy choices")
    resolved = json.loads((root / "resolved-config-preflight.json").read_text())
    training_seconds = resolved["budget"]["max_seconds"]
    if resolved["budget"]["iterations"] != 0 or not 0 < training_seconds < hours * 3600:
        raise ValueError(
            "Expected time-budgeted training with reserved evaluation time"
        )
    if digest(root / "config.toml") != preflight["config_sha256"]:
        raise RuntimeError("Config changed since preflight")
    if subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=workspace, text=True
    ).strip():
        raise RuntimeError("Commit the isolated implementation before launch")
    sources = dict(preflight["frozen_source_sha256"])
    paths = [
        *sorted((workspace / "poc").glob("*.py")),
        *sorted((workspace / "poc").glob("*.cpp")),
        *sorted((workspace / "poc").rglob("*.hpp")),
        workspace / "poc/reference_contract.json",
        *sorted((workspace / "poc").glob("*.so")),
        workspace / "resume_native.py",
        workspace / "run_native_training.py",
        workspace / "pyproject.toml",
        root / "config.toml",
        pilot / "source/uv.lock",
        pilot / "source/pyproject.toml",
        pilot / "continuation-20261122/watch_gameplay_parallel.py",
        pilot / "continuation-20261122/gameplay_matches_parallel.py",
        pilot / "value_player.py",
        pilot / "observer-inputs/historical_evaluation.py",
    ]
    sources.update({str(p): digest(p) for p in paths})
    started = datetime.now(UTC)
    plan = {
        "started_at": started.isoformat(),
        "target_finish": (started + timedelta(hours=hours)).isoformat(),
        "hours": hours,
        "training_budget_seconds": training_seconds,
        "minimum_iteration": 17,
        "estimated_additional_iterations": 12,
        "estimated_final_iteration": 27,
        "pilot": str(pilot),
        "parent_checkpoint": resolved["initial_checkpoint"],
        "historical_checkpoint": str(
            pilot / "strength-faceoffs-20261122/inputs/old29.pth"
        ),
        "expand_faceoffs": expand_faceoffs,
        "source_sha256": sources,
        "backend_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=workspace, text=True
        ).strip(),
        "sequence": "Soft 20-hour training budget, finishing a started generation; then unchanged cheap screens for every checkpoint; native search512 trajectory faceoffs at CP17, every fourth checkpoint and final. Spare time extends the same fixed match list, independent of outcomes.",
        "automatic_restart": False,
        "termination": "Soft overall time target; finish each started training iteration and evaluation round-robin. Complete all cheap screens and at least 128 games per scheduled full-search match even if that overshoots. Kill the recorded process group to cancel all work.",
    }
    write(root / "plan.json", plan)
    environment = {
        "PYTHONPATH": str(pilot / "source/src") + os.pathsep + str(workspace),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "MPLCONFIGDIR": "/private/tmp/skyjo-native-mpl",
    }
    command = [
        "/usr/bin/caffeinate",
        "-i",
        "-s",
        sys.executable,
        str(Path(__file__).resolve()),
        "sequence",
        str(root),
    ]
    with (root / "sequence-console.log").open("xb") as log:
        process = subprocess.Popen(
            command,
            cwd=workspace,
            env=os.environ | environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    write(
        root / "launch.json",
        {
            "status": "launched",
            "pid": process.pid,
            "process_group": process.pid,
            "command": command,
            "environment_overrides": environment,
            "started_at": plan["started_at"],
            "target_finish": plan["target_finish"],
            "backend_revision": plan["backend_revision"],
            "automatic_restart": False,
        },
    )
    print(
        json.dumps(
            {
                "pid": process.pid,
                "root": str(root),
                "target_finish": plan["target_finish"],
            }
        ),
        flush=True,
    )


@app.command()
def sequence(root: Path):
    from poc.sequence import sequence as run_sequence

    run_sequence(root)


if __name__ == "__main__":
    app()
