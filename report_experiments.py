"""Status: manual
Purpose: Inspect recorded run status and summarize saved paired matches.
"""

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Inspect local experiment artifacts without running an experiment.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

JsonOutput = Annotated[bool, typer.Option("--json", help="Write JSON to stdout.")]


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
    unit = "opening rounds" if result["first_round"] else "games"
    typer.echo(
        f"{result['game_count']:,} {unit} in {result['pairs']:,} seat-swapped pairs"
    )
    low, high = result["win_credit_ci95"]
    typer.echo(
        f"Variant  {result['variant_wins']:,} wins, {result['ties']:,} ties, "
        f"{result['control_wins']:,} losses"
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
