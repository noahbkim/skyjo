"""Status: manual
Purpose: Compare checkpoints on frozen Skyjo behavior probes with optional paired search.
"""

from pathlib import Path
from typing import Annotated

import typer


def run(
    checkpoint: Annotated[
        list[Path], typer.Option(help="Two-player .pth file; repeat per model.")
    ],
    output: Annotated[Path, typer.Option(help="New output directory.")],
    label: Annotated[
        list[str] | None, typer.Option(help="Display label per checkpoint, in order.")
    ] = None,
    search: Annotated[
        bool, typer.Option(help="Run the small four-seed search panel.")
    ] = False,
    search_label: Annotated[
        list[str] | None, typer.Option(help="Limit --search to named checkpoints.")
    ] = None,
) -> Path:
    from skyjo.experiments.behavior_diagnostics import run_comparison

    names = label or [path.stem for path in checkpoint]
    if len(names) != len(checkpoint) or len(set(names)) != len(names) or not all(names):
        raise typer.BadParameter(
            "Supply one unique --label per checkpoint when names collide."
        )
    if search_label and (not search or not set(search_label).issubset(names)):
        raise typer.BadParameter(
            "--search-label requires --search and a supplied checkpoint label."
        )
    report = run_comparison(
        dict(zip(names, checkpoint, strict=True)),
        output,
        set(search_label or names) if search else set(),
    )
    typer.echo(report)
    return report


if __name__ == "__main__":
    typer.run(run)
