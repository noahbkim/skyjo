"""Compile the CPU extension and load a cached build for interactive play."""

import importlib.util
import os
import shlex
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .build_info import source_digest


class NativeBuildUnavailable(RuntimeError):
    """This machine cannot build or load the native extension."""


def compile_native(output: Path, digest: str, *, debug: bool = False) -> None:
    source = Path(__file__).with_name("native.cpp")
    command = [
        *shlex.split(os.environ.get("CXX") or "c++"),
        "-std=c++17",
        *(["-O0", "-g"] if debug else ["-O3"]),
        "-fPIC",
        "-shared",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        f'-DSKYJO_SOURCE_DIGEST="{digest}"',
        "-I" + sysconfig.get_path("include"),
        "-I" + str(Path(torch.__file__).parent / "include"),
        "-I" + np.get_include(),
        str(source),
    ]
    if sys.platform == "darwin":
        command += ["-undefined", "dynamic_lookup", "-framework", "Accelerate"]
        requirements = "Install the Xcode Command Line Tools (xcode-select --install)."
    elif sys.platform.startswith("linux"):
        command += ["-lblas"]
        requirements = (
            "Install a C++17 compiler and the BLAS development headers and library."
        )
    else:
        raise NativeBuildUnavailable("The native build supports macOS and Linux.")

    # A competing process or an interrupted build must never expose a partial library.
    with TemporaryDirectory(dir=output.parent) as stage:
        temporary = Path(stage) / output.name
        try:
            result = subprocess.run(
                [*command, "-o", str(temporary)],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            raise NativeBuildUnavailable(f"{requirements} {error}") from error
        if result.returncode:
            lines = result.stderr.strip().splitlines()
            detail = next((line for line in lines if "error:" in line), None)
            detail = detail or (
                lines[-1] if lines else f"Compiler exited {result.returncode}"
            )
            raise NativeBuildUnavailable(f"{requirements} {detail}")
        temporary.replace(output)


def load_for_play() -> None:
    """Make a matching extension available to the ordinary native player imports."""
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        raise NativeBuildUnavailable("The native build supports macOS and Linux.")
    import fcntl

    name = f"{__package__}._native"
    digest = source_digest()
    default_cache = Path.home() / (
        "Library/Caches" if sys.platform == "darwin" else ".cache"
    )
    cache = Path(os.environ.get("XDG_CACHE_HOME") or default_cache) / "skyjo" / "native"
    # PyTorch supplies the pybind11 headers and NumPy supplies the bit-generator ABI.
    cache /= (
        f"{sysconfig.get_platform()}-torch{torch.__version__}-numpy{np.__version__}"
    )
    cache /= digest
    output = cache / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (cache / (output.name + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if name in sys.modules:
                if getattr(sys.modules[name], "source_digest", None) != digest:
                    raise RuntimeError(
                        "Native sources changed during play. Restart Skyjo to rebuild."
                    )
                return
            if not output.exists():
                compile_native(output, digest)
            spec = importlib.util.spec_from_file_location(name, output)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            if module.source_digest != digest:
                raise RuntimeError(f"Native source digest mismatch in {output}")
            sys.modules[name] = module
            sys.modules[__package__]._native = module
    except (ImportError, OSError) as error:
        raise NativeBuildUnavailable(
            f"Could not use the native build at {output}: {error}"
        ) from error
