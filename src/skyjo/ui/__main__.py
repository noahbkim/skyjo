"""Direct terminal entry point for python -m skyjo.ui."""

import typer

from skyjo.cli import play

if __name__ == "__main__":
    typer.run(play)
