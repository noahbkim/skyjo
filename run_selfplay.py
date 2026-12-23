"""Local self-play banks, immutable snapshots, and independent learners.

Status: manual
Purpose: Produce training data and fit students from the command line.
"""

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Generate local self-play games, freeze snapshots, and fit independent students.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)


@app.command()
def generate(
    bank: Path,
    config: Annotated[Path, typer.Option(help="Self-play, search, and worker recipe.")],
    checkpoint: Annotated[Path, typer.Option(help="Initial frozen actor weights.")],
    follow: Annotated[
        Path | None,
        typer.Option(help="Learner's published.json to check between tasks."),
    ] = None,
    games: Annotated[
        int | None,
        typer.Option(min=1, help="Total bank games to reach. Omit to keep playing."),
    ] = None,
    backend: Annotated[
        str, typer.Option(help="Actor implementation: python or native.")
    ] = "python",
):
    """Append complete games from a pinned teacher or a following actor."""
    from skyjo.experiments import continuous_generation

    result = continuous_generation.generate(
        bank, config, checkpoint, follow=follow, games=games, backend=backend
    )
    typer.echo(json.dumps(result, indent=2))


@app.command()
def snapshot(
    bank: Path,
    output: Annotated[
        Path, typer.Argument(help="Name or path for the snapshot JSON file.")
    ],
    start: Annotated[int, typer.Option(min=0, help="First game ID to include.")] = 0,
    stop: Annotated[
        int | None,
        typer.Option(
            min=1, help="Exclusive game ID. Defaults to the committed prefix."
        ),
    ] = None,
):
    """Freeze a complete range of games without copying the replay."""
    from skyjo.experiments.selfplay_bank import make_snapshot

    manifest = make_snapshot(bank, output, start=start, stop=stop)
    typer.echo(
        json.dumps(
            {
                "snapshot": str(output),
                "games": manifest["games"],
                "positions": manifest["positions"],
            }
        )
    )


@app.command()
def pool(
    output: Annotated[Path, typer.Argument(help="Immutable output pool manifest.")],
    source: Annotated[
        list[Path], typer.Option(help="Training snapshot. Repeat for each source.")
    ],
    exclude: Annotated[
        list[Path] | None,
        typer.Option(help="Holdout snapshot. Exclude its deal seeds across sources."),
    ] = None,
):
    """Combine selected self-play and recorded face-off games for a shared fit."""
    from skyjo.experiments.replay_pool import make_pool

    manifest = make_pool(source, output, exclude=exclude or ())
    typer.echo(
        json.dumps(
            {
                "pool": str(output),
                "games": manifest["games"],
                "positions": manifest["positions"],
                "fingerprint": manifest["fingerprint"],
            }
        )
    )


@app.command()
def fit(
    output: Annotated[
        Path, typer.Argument(help="This learner's own output directory.")
    ],
    config: Annotated[
        Path, typer.Option(help="Student architecture and training recipe.")
    ],
    snapshot: Annotated[
        Path | None, typer.Option(help="Frozen snapshot or pool for a one-shot fit.")
    ] = None,
    bank: Annotated[
        Path | None, typer.Option(help="Bank to watch for automatic fits.")
    ] = None,
    steps: Annotated[
        int | None, typer.Option(min=1, help="Exact optimizer steps per fit.")
    ] = None,
    every_games: Annotated[
        int | None, typer.Option(min=1, help="Fresh games per automatic fit.")
    ] = None,
    every_positions: Annotated[
        int | None,
        typer.Option(min=1, help="Fresh retained positions per automatic fit."),
    ] = None,
    replay_ratio: Annotated[
        float | None,
        typer.Option(help="Sampled positions per fresh position in automatic mode."),
    ] = None,
    window_positions: Annotated[
        int | None,
        typer.Option(min=1, help="Use recent whole games for automatic fits."),
    ] = None,
    initial_checkpoint: Annotated[
        Path | None,
        typer.Option(help="Continue a compatible student with its optimizer and RNG."),
    ] = None,
    max_fits: Annotated[
        int | None,
        typer.Option(min=1, help="Stop at this total number of automatic fits."),
    ] = None,
    recovery_steps: Annotated[
        int, typer.Option(min=1, help="Steps between in-progress recovery checkpoints.")
    ] = 1024,
):
    """Fit once on a fixed snapshot, or publish after each fresh-data threshold."""
    from skyjo.experiments import continuous_fit

    result = continuous_fit.fit(
        config,
        output,
        snapshot=snapshot,
        bank=bank,
        steps=steps,
        every_games=every_games,
        every_positions=every_positions,
        replay_ratio=replay_ratio,
        window_positions=window_positions,
        initial_checkpoint=initial_checkpoint,
        max_fits=max_fits,
        recovery_steps=recovery_steps,
    )
    typer.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
