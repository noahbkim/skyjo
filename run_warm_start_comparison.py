"""Status: manual
Purpose: Measure warm-start strength at matched amounts of new self-play.
Promote when: The comparison becomes part of a scheduled experiment.
"""

import logging
from pathlib import Path
from typing import Annotated, Literal

import typer

from skyjo.experiments.warm_start_comparison import compare_milestones


def compare(
    student_run: Annotated[
        Path, typer.Option(help="Recorded student run or stage directory.")
    ],
    parent: Annotated[Path, typer.Option(help="Frozen teacher checkpoint.")],
    added_games: Annotated[
        list[int],
        typer.Option(
            help="New self-play games since each arm's comparison start. Repeat for multiple milestones."
        ),
    ],
    output: Annotated[Path, typer.Option(help="Directory for matchup reports.")],
    control_run: Annotated[
        Path | None,
        typer.Option(help="Recorded small-model run or stage directory."),
    ] = None,
    backend: Literal["native", "reference"] = "native",
    seed_count: Annotated[
        int, typer.Option(min=1, help="Swapped-seat seed pairs per matchup.")
    ] = 64,
    seed: int = 20261130,
    workers: Annotated[int, typer.Option(min=1)] = 8,
    historical_start_iteration: Annotated[
        int | None,
        typer.Option(
            min=0,
            help="Use this recorded control checkpoint as the frozen parent and historical time origin.",
        ),
    ] = None,
) -> list[Path]:
    if backend == "native":
        from native_backend.poc.backend import verified_source_digest

        verified_source_digest()
    paths = compare_milestones(
        student_run=student_run,
        control_run=control_run,
        parent=parent,
        added_games=added_games,
        output=output,
        backend=backend,
        seed_count=seed_count,
        seed=seed,
        workers=workers,
        historical_start_iteration=historical_start_iteration,
    )
    for path in paths:
        typer.echo(path)
    return paths


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    typer.run(compare)


if __name__ == "__main__":
    main()
