"""Build the checkout-local native CPU extension for experiments and tests."""

import sysconfig
from pathlib import Path

import typer

from native_backend.poc.build import compile_native
from native_backend.poc.build_info import source_digest


def build(debug: bool = False) -> None:
    output = (
        Path(__file__).parent
        / "poc"
        / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    )
    compile_native(output, source_digest(), debug=debug)
    print(output)


if __name__ == "__main__":
    typer.run(build)
