"""Status: experimental. Purpose: Build the standalone native CPU extension.
Promote when: the prototype's measured gains warrant a maintained backend.
"""

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import torch
import typer


def build(debug: bool = False) -> None:
    root = Path(__file__).parent
    output = root / "poc" / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    command = [
        "c++",
        "-std=c++17",
        "-O0" if debug else "-O3",
        "-g",
        "-fPIC",
        "-shared",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
    ]
    if sys.platform == "darwin":
        command += ["-undefined", "dynamic_lookup"]
        libraries = ["-framework", "Accelerate"]
    else:
        libraries = ["-lblas"]
    temporary = output.with_suffix(".building.so")
    command += [
        "-I" + sysconfig.get_path("include"),
        "-I" + str(Path(torch.__file__).parent / "include"),
        str(root / "poc/native.cpp"),
        "-o",
        str(temporary),
    ]
    command += libraries
    subprocess.run(command, check=True)
    os.replace(temporary, output)
    print(output)


if __name__ == "__main__":
    typer.run(build)
