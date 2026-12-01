"""Status: manual
Purpose: Backfill and follow a local experiment's concise activity log.
Promote when: The training controller owns all validation and faceoff stages.
"""

from pathlib import Path
from typing import Annotated

import typer

from skyjo.analytics.activity_log import write_activity_log


def watch_training(
    run: Annotated[
        Path, typer.Argument(help="Experiment root or standalone training run")
    ],
    follow: Annotated[
        bool, typer.Option(help="Keep updating through completion")
    ] = False,
) -> None:
    """Write activity.log in the selected run directory."""
    write_activity_log(run, follow=follow)


if __name__ == "__main__":
    typer.run(watch_training)
