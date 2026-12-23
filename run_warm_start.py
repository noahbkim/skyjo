"""
Status: experimental
Purpose: Compare a replay-warmed 204k Skyjo student with a 99k trajectory.
Promote when: Other online studies need a shared teacher generation.
"""

import json
import logging
import os
from pathlib import Path
from typing import Annotated

import typer


def run_warm_start(
    mode: Annotated[
        str,
        typer.Argument(
            help="Use plan to preview CP26→37 or historical to train the student. The CP37 live recipe uses cp37-plan, student or paired."
        ),
    ] = "plan",
    output: Annotated[Path | None, typer.Option(help="Experiment directory")] = None,
    iterations: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Online generations (historical default 11, CP37 live default 4)",
        ),
    ] = None,
    allow_dirty: Annotated[
        bool,
        typer.Option("--allow-dirty", help="Record a run from a modified checkout"),
    ] = False,
    behavior_probes: Annotated[
        bool,
        typer.Option(
            "--behavior-probes", help="Run the behavior probes on saved checkpoints"
        ),
    ] = False,
):
    """Inspect the plan, or explicitly train and evaluate the selected arms."""
    from skyjo.experiments.warm_start import experiment

    if output is None:
        output = Path(
            ".runs/cp26-to-cp37-warm-start"
            if mode in {"plan", "historical"}
            else ".runs/cp37-warm-start"
        )
    result = experiment(
        Path(__file__).resolve().parent,
        output.resolve(),
        mode,
        iterations=iterations,
        allow_dirty=allow_dirty,
        behavior_probes=behavior_probes,
    )
    typer.echo(json.dumps(result, default=str, indent=2))


if __name__ == "__main__":
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "1"
    logging.basicConfig(level=logging.INFO)

    typer.run(run_warm_start)
