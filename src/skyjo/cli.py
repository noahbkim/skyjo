"""Command-line entry points. Load each workflow only when selected."""

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Play Skyjo, train a model, compare checkpoints and inspect recorded runs.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
JsonOutput = Annotated[bool, typer.Option("--json", help="Write JSON to stdout.")]


def _checkout() -> Path:
    """Record the revision that supplied the code, regardless of the working directory."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists() or not (root / "uv.lock").is_file():
        raise typer.BadParameter(
            "Training and comparison require a Skyjo Git checkout with uv.lock. "
            "Run uv sync --locked in the checkout and use its skyjo command."
        )
    return root


@app.command()
def play(
    preset: Annotated[
        Path | None, typer.Option(help="Load a matchup TOML preset")
    ] = None,
    recording: Annotated[
        Path | None, typer.Option(help="Open a game recording")
    ] = None,
):
    """Play against the bundled opponent or open a recording."""
    from skyjo.ui.app import SkyjoApp

    SkyjoApp(preset=preset, recording=recording).run()


@app.command()
def train(
    config: Annotated[Path, typer.Option(help="Self-play recipe in TOML or JSON.")],
    runs_dir: Path = Path(".runs"),
    allow_dirty: Annotated[bool, typer.Option("--allow-dirty")] = False,
    activity_log: Path | None = None,
) -> None:
    """Train a model with self-play and save checkpoints and replay."""
    repository = _checkout()
    from skyjo.experiments import selfplay_training

    result = selfplay_training.launch(
        config,
        runs_dir,
        repository=repository,
        entrypoint="skyjo train",
        allow_dirty=allow_dirty,
        activity_path=activity_log,
    )
    typer.echo(f"Run directory: {result.path}")


@app.command()
def compare(
    control: Annotated[Path, typer.Option(help="Control checkpoint.")],
    variant: Annotated[
        Path | None, typer.Option(help="Variant checkpoint. Defaults to control.")
    ] = None,
    control_settings: Annotated[
        Path | None, typer.Option(help="Optional contestant TOML.")
    ] = None,
    variant_settings: Annotated[
        Path | None, typer.Option(help="Optional contestant TOML.")
    ] = None,
    iterations: Annotated[
        int, typer.Option(min=1, help="Default search budget for either contestant.")
    ] = 128,
    seed_count: Annotated[int, typer.Option(min=1)] = 32,
    seed: int = 0,
    workers: Annotated[int, typer.Option(min=1)] = 1,
    threads: Annotated[int, typer.Option(min=1)] = 1,
    runs_dir: Path = Path(".runs"),
    allow_dirty: bool = False,
    first_round: Annotated[
        bool,
        typer.Option(help="Stop after the first round from a fresh zero-score game."),
    ] = False,
    activity_log: Path | None = None,
    capture_training: Annotated[
        bool,
        typer.Option(
            help="Save full-game histories and training rows for each search player's moves."
        ),
    ] = True,
) -> Path:
    """Compare checkpoints on paired deals, swapping seats for each seed."""
    repository = _checkout()
    from skyjo.experiments import contestants, evaluation

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = evaluation.EvaluationConfig(
        contestants.from_file(control, control_settings, iterations=iterations),
        contestants.from_file(
            variant or control, variant_settings, iterations=iterations
        ),
        seed_count=seed_count,
        seed=seed,
        workers=workers,
        threads=threads,
        first_round=first_round,
    )
    path = evaluation.launch_comparison(
        settings,
        runs_dir,
        repository=repository,
        entrypoint="skyjo compare",
        allow_dirty=allow_dirty,
        activity_path=activity_log,
        capture_training=capture_training,
    )
    typer.echo(f"Report: {path / 'comparison.json'}")
    if capture_training and evaluation.supports_training_capture(settings):
        typer.echo(f"Training snapshot: {path / 'faceoff-replay' / 'snapshot.json'}")
    return path


@app.command()
def status(
    runs: Annotated[
        list[Path] | None, typer.Argument(help="Run directories or status files.")
    ] = None,
    root: Annotated[Path, typer.Option(help="Search direct children here.")] = Path(
        ".runs"
    ),
    limit: Annotated[
        int, typer.Option(min=1, help="Number of recent runs to show.")
    ] = 8,
    json_output: JsonOutput = False,
) -> None:
    """Read the latest recorded state for recent runs or the paths you select."""
    from skyjo.analytics.experiment_status import collect_status

    try:
        rows = collect_status(runs or (), root=root, limit=limit)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_output:
        typer.echo(json.dumps(rows))
        return
    if not rows:
        typer.echo(f"No recorded run status found under {root}.")
    for row in rows:
        source = Path(row["source"])
        if source.is_relative_to(Path.cwd()):
            source = source.relative_to(Path.cwd())
        fields = [str(source), row["state"], row["phase"], row["updated"]]
        typer.echo("  ".join(str(field) for field in fields if field is not None))
        progress = [f"{key}={value}" for key, value in row["progress"].items()]
        if row["detail"]:
            progress.append(row["detail"])
        if progress:
            typer.echo("  " + "  ".join(progress))


@app.command()
def match(
    reports: Annotated[
        list[Path],
        typer.Argument(help="One or more saved game reports for the same matchup."),
    ],
    seed: Annotated[int, typer.Option(min=0, help="Paired bootstrap seed.")] = 0,
    json_output: JsonOutput = False,
) -> None:
    """Pool seat-swapped games and summarize the variant's results."""
    from skyjo.analytics.match_reports import summarize_reports

    try:
        result = summarize_reports(reports, seed=seed)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    if json_output:
        typer.echo(json.dumps(result))
        return
    for role, actor in result["checkpoints"].items():
        typer.echo(f"{role.capitalize()}  {actor.get('path') or actor.get('sha256')}")
    unit = "Opening rounds" if result["first_round"] else "Games"
    typer.echo(
        f"{unit}  {result['game_count']:,}    Seat-swapped pairs  {result['pairs']:,}"
    )
    low, high = result["win_credit_ci95"]
    typer.echo(
        f"Variant wins  {result['variant_wins']:,}    Ties  {result['ties']:,}    "
        f"Control wins  {result['control_wins']:,}"
    )
    typer.echo(
        f"Win credit  {result['variant_win_fraction']:.2%} "
        f"(paired 95% CI {low:.2%} to {high:.2%})"
    )
    if not result["first_round"] or result["rounds"] is None:
        score_unit = "opening round" if result["first_round"] else "game"
        typer.echo(
            f"Score margin (control minus variant)  "
            f"{result['control_minus_variant_margin']:+.2f} per {score_unit}"
        )
    if result["rounds"] is not None:
        low, high = result["control_minus_variant_points_per_round_ci95"]
        typer.echo(
            f"Points per round (control minus variant)  "
            f"{result['control_minus_variant_points_per_round']:+.3f} "
            f"(paired 95% CI {low:+.3f} to {high:+.3f}, {result['rounds']:,} rounds)"
        )


if __name__ == "__main__":
    app()
