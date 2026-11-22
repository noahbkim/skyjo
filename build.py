"""Status: experimental. Purpose: Build the standalone native CPU extension.
Promote when: the prototype's measured gains warrant a maintained backend.
"""
from pathlib import Path
import subprocess
import sys
import sysconfig

import torch
import typer


def build(debug: bool = False) -> None:
    root = Path(__file__).parent
    output = root / "poc" / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    command = ["c++", "-std=c++17", "-O0" if debug else "-O3", "-g", "-fPIC", "-shared", "-ffp-contract=off", "-Wall", "-Wextra"]
    if sys.platform == "darwin":
        command += ["-undefined", "dynamic_lookup"]
    command += ["-I" + sysconfig.get_path("include"), "-I" + str(Path(torch.__file__).parent / "include"), str(root / "poc/native.cpp"), "-o", str(output)]
    subprocess.run(command, check=True)
    print(output)


if __name__ == "__main__":
    typer.run(build)
