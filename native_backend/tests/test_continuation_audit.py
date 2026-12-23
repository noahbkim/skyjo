import copy

import numpy as np
import pytest
import torch

from native_backend.poc.continuation_audit import verify_restore
from skyjo.experiments.runs import file_digest


def test_restore_gate_checks_adam_rng_cursor_and_replay_not_only_weights(tmp_path):
    original = tmp_path / "original"
    child = tmp_path / "child"
    original.mkdir()
    child.mkdir()
    for folder in (original, child):
        np.save(folder / "positions.npy", np.array([2, 7, 4]))
    expected = {"positions.npy": file_digest(original / "positions.npy")}
    parent = {
        "model_state_dict": {"w": torch.tensor([1.0])},
        "progress": {"iteration": 15, "optimizer_steps": 387563},
        "sampling_rng_state": np.random.default_rng(8).bit_generator.state,
        "rng_state": {"torch_cpu": torch.get_rng_state()},
        "continuation_state": {"next_game_index": 30720},
        "scheduler_state_dict": None,
        "optimizer_state_dict": {
            "state": {0: {"exp_avg": torch.tensor([0.3])}},
            "param_groups": [{"params": [0], "lr": 0.0001}],
        },
    }
    restored = copy.deepcopy(parent)
    restored["optimizer_state_dict"]["param_groups"][0]["lr"] = 0.001
    assert verify_restore(parent, restored, original, child, expected)["passed"]
    for key in ("optimizer_state_dict", "sampling_rng_state", "continuation_state"):
        broken = copy.deepcopy(restored)
        if key == "optimizer_state_dict":
            broken[key]["state"][0]["exp_avg"].zero_()
        elif key == "sampling_rng_state":
            broken[key] = np.random.default_rng(9).bit_generator.state
        else:
            broken[key]["next_game_index"] = 0
        with pytest.raises(RuntimeError):
            verify_restore(parent, broken, original, child, expected)
    np.save(child / "positions.npy", np.array([7, 2, 4]))
    with pytest.raises(RuntimeError, match="Replay contents changed"):
        verify_restore(parent, restored, original, child, expected)
