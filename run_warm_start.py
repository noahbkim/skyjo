"""
Status: experimental
Purpose: Compare a replay-warmed 204k Skyjo student with a continued 99k teacher.
Promote when: Other online studies need a shared teacher generation.
"""

import json
import logging
import os
from pathlib import Path
from typing import Annotated

import typer


def run_warm_start(
    mode: Annotated[str, typer.Argument(help="plan, student, or paired")] = "plan",
    output: Annotated[Path, typer.Option(help="Experiment directory")] = Path(
        ".runs/cp37-warm-start"
    ),
    iterations: Annotated[
        int,
        typer.Option(min=1, help="Online generations per arm after the shared batch"),
    ] = 4,
    allow_dirty: Annotated[
        bool,
        typer.Option("--allow-dirty", help="Record a run from a modified checkout"),
    ] = False,
):
    """Inspect the plan, or explicitly train and evaluate the selected arms."""
    from skyjo.experiments.warm_start import experiment

    result = experiment(
        Path(__file__).resolve().parent,
        output.resolve(),
        mode,
        iterations=iterations,
        allow_dirty=allow_dirty,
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
