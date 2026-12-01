"""Status: manual
Purpose: Quickly report online-training progress, behavior, and concept checks.
Promote when: A scheduled observer needs to publish these existing analytics.
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from skyjo.analytics.training_status import build_report, render_markdown, save_plot


def report_training(
    run: Annotated[Path, typer.Argument(help="Experiment root or training child")],
    output: Annotated[
        Path | None, typer.Option(help="Write report.md and report.json here")
    ] = None,
    baseline: Annotated[
        list[Path] | None,
        typer.Option(help="Earlier training runs; otherwise use the experiment plan"),
    ] = None,
    recent: Annotated[
        int, typer.Option(help="Completed iterations in pooled recent stats", min=1)
    ] = 4,
    plot: Annotated[
        bool, typer.Option(help="Also save trajectory.png; requires --output")
    ] = False,
) -> dict:
    """Read small metadata/log files only; never load weights or replay arrays."""
    if plot and output is None:
        raise ValueError("--plot requires --output")
    report = build_report(Path(run), baselines=tuple(baseline or ()), recent=recent)
    markdown = render_markdown(report)
    if output is not None:
        output = Path(output).resolve()
        if output.is_relative_to(Path(report["root"])):
            raise ValueError("Use an output directory outside the source experiment")
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "report.md").write_text(markdown)
        if plot:
            save_plot(report, output / "trajectory.png")
        typer.echo(f"Report: {output / 'report.md'}")
    else:
        typer.echo(markdown)
    return report


def main() -> None:
    typer.run(report_training)


if __name__ == "__main__":
    main()
