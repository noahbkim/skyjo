"""Narrow, explicit Python interface to the compiled search backend."""

from dataclasses import asdict

import numpy as np

from . import _native
from .state import pack


def make_batch(slots, config, iterations):
    supported = (
        config.root_strategy == "puct"
        and config.interior_strategy == "puct"
        and config.valuation == "current_mixture"
        and config.fpu_mode == "parent"
        and not config.after_state_evaluate_all_children
        and config.boundary_samples == 1
        and config.replicas == 1
        and config.action_strategy == "visits"
        and config.target_strategy in ("visits", "legacy")
    )
    if not supported:
        raise ValueError(
            "Prototype requires sampled PUCT/current-mixture, parent FPU, one boundary sample, one tree and visit policies"
        )
    return _native.Batch(slots, asdict(config), iterations)


def action_policy(result, temperature):
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    groups = np.asarray(result["groups"])
    reps = np.flatnonzero(result["visits"])
    weights = np.zeros(28, np.float32)
    if temperature == 0:
        weights[int(np.argmax(result["visits"]))] = 1
    else:
        logs = np.log(result["visits"][reps])
        probabilities = np.exp((logs - logs.max()) / temperature)
        probabilities /= probabilities.sum()
        for rep, probability in zip(reps, probabilities, strict=True):
            members = groups == groups[rep]
            weights[members] = probability / members.sum()
    return weights


def search(state, evaluator, iterations, config, rng):
    """Diagnostic adapter using the reference evaluator's fixed-seat contract."""
    from .state import unpack

    batch = make_batch(1, config, iterations)
    batch.set(0, pack(state), rng)
    while not batch.done():
        spatial, _, _ = batch.advance()
        if not len(spatial):
            continue
        states = [unpack(row) for row in batch.pending_states()]
        predictions = evaluator.evaluate(states)
        values = np.stack(
            [
                np.roll(p.value, -s.turn % 2)
                for s, p in zip(states, predictions, strict=True)
            ]
        )
        policies = np.stack([p.policy for p in predictions])
        batch.submit(values.astype(np.float32), policies.astype(np.float32))
    return batch.result(0)
