"""Status: experimental
Purpose: Audit repeated full-game outcomes and run paired fixed-data CP26 refits.
Promote when: Repeated-outcome target construction is used in online training.
"""

from pathlib import Path
from typing import Annotated

import typer

from poc import branch_probe, branch_refit


def run_probe(
    stage: Annotated[
        str, typer.Argument(help="prepare, pilot, rollouts, audit, fit, or summarize")
    ],
    output: Annotated[Path, typer.Option(help="Local experiment artifact directory")],
    parent: Annotated[
        Path | None, typer.Option(help="Training checkpoint for prepare")
    ] = None,
    replay: Annotated[
        Path | None, typer.Option(help="Read-only source replay for prepare")
    ] = None,
    seed: Annotated[int, typer.Option()] = 2026112417,
    workers: Annotated[int, typer.Option()] = 2,
) -> None:
    """Run one explicit bounded stage; never launches online self-play training."""
    output = output.resolve()
    if stage == "prepare":
        if parent is None or replay is None:
            raise ValueError("prepare requires parent and replay paths")
        branch_probe.prepare(output, parent.resolve(), replay.resolve(), seed=seed)
    elif stage in ("pilot", "rollouts"):
        branch_probe.rollouts(output, workers=workers, pilot=stage == "pilot")
    elif stage == "audit":
        branch_probe.audit(output)
    elif stage == "fit":
        branch_refit.fit(output)
    elif stage == "summarize":
        branch_refit.summarize(output)
    else:
        raise ValueError(f"Unknown stage: {stage}")


if __name__ == "__main__":
    typer.run(run_probe)
