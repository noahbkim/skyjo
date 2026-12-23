"""Source changes must not silently use previously compiled/reviewed semantics."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from native_backend.poc import _native, compatibility
from skyjo.learning import policy


def test_source_edit_requires_a_new_build(tmp_path):
    source = Path(__file__).resolve().parents[1] / "poc"
    package = tmp_path / "native_backend" / "poc"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()
    for name in ("__init__.py", "backend.py", "build_info.py", "native.cpp"):
        shutil.copyfile(source / name, package / name)
    shutil.copytree(source / "native", package / "native")
    (package / Path(_native.__file__).name).symlink_to(_native.__file__)
    with (package / "native/state.hpp").open("a") as stream:
        stream.write("\n// Unbuilt edit in an isolated copy.\n")
    result = subprocess.run(
        [sys.executable, "-c", "import native_backend.poc.backend"],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "Native backend is stale" in result.stderr


def test_changed_reference_model_requires_review(tmp_path, monkeypatch):
    altered = tmp_path / "policy.py"
    altered.write_text(Path(policy.__file__).read_text() + "\n# Changed computation\n")
    monkeypatch.setattr(policy, "__file__", str(altered))
    compatibility.require_reference_contract.cache_clear()
    try:
        with pytest.raises(ValueError, match="skyjo.learning.policy"):
            compatibility.require_reference_contract("model")
    finally:
        compatibility.require_reference_contract.cache_clear()


def test_worker_and_interactive_player_share_one_extension(tmp_path, monkeypatch):
    from native_backend.poc import build, player, training
    from native_backend.poc.backend import native, verified_source_digest

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    build.load_for_play()
    assert native is _native is sys.modules["native_backend.poc._native"]
    assert verified_source_digest() == native.source_digest
    assert training.Inference is player.Inference
    assert "poc._native" not in sys.modules
