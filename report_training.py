"""Summarize completed training iterations from a run's recorded events."""

import json
from pathlib import Path
from typing import Annotated

import typer

from skyjo.analytics.training_status import build_report, render_markdown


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
) -> dict:
    """Show recent throughput and fitting metrics. --output also saves the full JSON history."""
    report = build_report(Path(run), baselines=tuple(baseline or ()), recent=recent)
    markdown = render_markdown(report)
    if output is not None:
        output = Path(output).resolve()
        if output.is_relative_to(Path(report["root"])):
            raise ValueError("Use an output directory outside the source experiment")
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "report.md").write_text(markdown)
        typer.echo(f"Report: {output / 'report.md'}")
    else:
        typer.echo(markdown)
    return report


def main() -> None:
    typer.run(report_training)


if __name__ == "__main__":
    main()
