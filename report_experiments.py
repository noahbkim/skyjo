"""Compatibility entry point for local status and match reporting scripts."""

import typer

from skyjo.cli import match, status

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
app.command()(status)
app.command()(match)

if __name__ == "__main__":
    app()
