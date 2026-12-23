"""Reject invalid work at the native boundary before it can corrupt a search."""

import os
import subprocess
import sys
from dataclasses import dataclass

import numpy as np
import pytest

from native_backend.poc import _native
from native_backend.poc.search import make_batch, native_options
from skyjo.search.configuration import SearchConfig


def pending_batch():
    batch = make_batch(2, SearchConfig(), 4)
    for slot in range(2):
        batch.set(
            slot,
            _native.fresh(np.random.default_rng(slot)),
            np.random.default_rng(slot),
        )
    inputs = batch.advance()
    return batch, inputs


def test_empty_slot_result_is_an_exception_not_a_process_crash():
    # Keep this regression isolated: the prototype dereferenced a null Tree here.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import resource
from skyjo.search.configuration import SearchConfig
from native_backend.poc.search import make_batch
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
try:
    make_batch(1, SearchConfig(), 4).result(0)
except (ValueError, RuntimeError):
    pass
else:
    raise AssertionError('empty result accepted')
""",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("operation", ["remove", "replace"])
def test_pending_predictions_prevent_slot_mutation(operation):
    batch, _ = pending_batch()
    with pytest.raises(RuntimeError, match="pending"):
        if operation == "remove":
            batch.remove(0)
        else:
            batch.set(
                0, _native.fresh(np.random.default_rng(7)), np.random.default_rng(8)
            )


def test_transposed_predictions_are_rejected_before_consuming_the_batch():
    batch, (_, _, mask) = pending_batch()
    values = np.full((2, 2), 0.5, np.float32)
    policy = mask / mask.sum(axis=1, keepdims=True)
    with pytest.raises(ValueError, match="shape"):
        batch.submit(values, policy.T.copy())
    assert batch.pending_slots() == [0, 1]
    batch.submit(values, policy)


@pytest.mark.parametrize(
    "index,value", [(50, 17), (74, -1), (89, -1), (90, 3), (91, 15)]
)
def test_invalid_packed_state_is_rejected(index, value):
    state = _native.fresh(np.random.default_rng(4))
    state[index] = value
    with pytest.raises(ValueError, match="state"):
        _native.inspect(state)


def test_new_search_options_cannot_be_silently_ignored():
    @dataclass(frozen=True)
    class ExtendedConfig(SearchConfig):
        new_exploration_rule: bool = False

    with pytest.raises(ValueError, match="new_exploration_rule"):
        make_batch(1, ExtendedConfig(), 4)
    with pytest.raises(ValueError, match="new_exploration_rule"):
        _native.Batch(
            1, native_options(SearchConfig()) | {"new_exploration_rule": True}, 4
        )


def test_invalid_prediction_in_later_row_preserves_all_pending_work():
    batch, (_, _, mask) = pending_batch()
    values = np.full((2, 2), 0.5, np.float32)
    policy = mask / mask.sum(axis=1, keepdims=True)
    invalid = values.copy()
    invalid[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        batch.submit(invalid, policy)
    assert batch.pending_slots() == [0, 1]
    # If row zero had been consumed, this resubmission would fail.
    batch.submit(values, policy)
    assert batch.pending_slots() == []


def test_state_adapter_does_not_wrap_large_turn_counters():
    from dataclasses import replace

    from native_backend.poc.state import pack, unpack

    state = unpack(_native.fresh(np.random.default_rng(1)))
    with pytest.raises(ValueError, match="int16"):
        pack(replace(state, turn=65536))
