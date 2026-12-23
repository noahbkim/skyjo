"""Status: manual
Purpose: Refresh or analyze private hosted replays and report player statistics.
Promote when: A scheduled report or the owner console needs these metrics.
"""

import json
import os
from pathlib import Path
from typing import Annotated

import typer

from .skyjo_web.replay_exports import replay_paths, sync_replays
from .skyjo_web.stats_report import write_report


def run(
    replays: Annotated[
        Path | None,
        typer.Argument(
            help="Directory of owner replay exports. Defaults to OUTPUT/replays."
        ),
    ] = None,
    *,
    output: Annotated[
        Path, typer.Option(help="Local reports and grading cache.")
    ] = Path(".runs/hosted-web/outputs/player-stats"),
    sync: Annotated[
        bool, typer.Option("--sync", help="Refresh replays from skyjo.urolyi.com.")
    ] = False,
    workers: Annotated[
        int, typer.Option(min=1, help="Parallel games to grade locally.")
    ] = 1,
    branch_visits: Annotated[
        int, typer.Option(min=1, help="Visits per action on disagreements.")
    ] = 256,
) -> Path:
    directory = replays if replays is not None else output / "replays"
    if sync:
        secret = os.environ.get("SKYJO_OWNER")
        if not secret:
            access = Path(".runs/hosted-web/production-access.json")
            if not access.is_file():
                raise typer.BadParameter(
                    "Set SKYJO_OWNER to refresh production replays."
                )
            secret = json.loads(access.read_bytes())["owner"]
        typer.echo("Refreshing eligible site replays…", err=True)
        paths = sync_replays(directory, "https://skyjo.urolyi.com", secret)
    else:
        if not directory.is_dir():
            raise typer.BadParameter(
                f"Supply an export directory or use --sync. Missing {directory}"
            )
        paths = replay_paths(directory)
        if not paths and not (directory / ".eligible-replays.json").exists():
            raise typer.BadParameter(f"No replay exports in {directory}")
    typer.echo(f"Reviewing {len(paths)} replay exports…", err=True)
    report = write_report(paths, output, workers=workers, branch_visits=branch_visits)
    total = report["pooled"]
    typer.echo(
        f"{total['games']} games, {len(report['players'])} players, "
        f"{total['decisions']:,} human decisions. {output / 'report.md'}"
    )
    return output / "report.json"


if __name__ == "__main__":
    typer.run(run)
