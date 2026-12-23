import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    path = tmp_path_factory.mktemp("hosted-release") / "cp13.npz"
    # Use the real CLI in a fresh process. Native tests already load this
    # extension as poc._native, while the app uses native_backend.poc._native.
    subprocess.run(
        [sys.executable, "-m", "web.export_opponent", str(path)],
        cwd=ROOT,
        check=True,
        timeout=90,
    )
    return path


def test_released_opponent_plays_reproducibly_without_torch(artifact):
    program = """
import sys
sys.modules["torch"] = None
import numpy as np
from skyjo.engine import game
from skyjo.simulation.decisions import validate_probabilities
from web.skyjo_web.native_runtime import load_opponent

new_player = load_opponent(sys.argv[1])
env = np.random.default_rng(5)
state = game.start_round(game.new(players=2, rng=env), rng=env)
first, second = (new_player(np.random.default_rng(68)) for _ in range(2))
saved = second.rng.bit_generator.state
first_move = first.get_action_probabilities(state)
validate_probabilities(state, first_move)
assert saved == second.rng.bit_generator.state != first.rng.bit_generator.state
np.testing.assert_array_equal(first_move, second.get_action_probabilities(state))
"""
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        cwd=ROOT,
        check=True,
        timeout=90,
    )


@pytest.mark.parametrize(
    ("field", "expected_error"),
    [("weight", "release digest"), ("policies", "disagree with the reference")],
)
def test_startup_rejects_modified_release(artifact, tmp_path, field, expected_error):
    with np.load(artifact, allow_pickle=False) as archive:
        data = dict(archive)
    key = (
        next(name for name in data if name.startswith("weight."))
        if field == "weight"
        else field
    )
    data[key].flat[0] += 1
    path = tmp_path / "modified.npz"
    np.savez(path, **data)
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "from web.skyjo_web.native_runtime import load_opponent\n"
                "load_opponent(sys.argv[1])"
            ),
            str(path),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode != 0
    assert expected_error in process.stderr
