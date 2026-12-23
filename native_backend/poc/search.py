"""Narrow, explicit Python interface to the compiled search backend."""

from dataclasses import asdict

import numpy as np

from .backend import native
from .compatibility import require_reference_contract
from .state import pack

# Every reference option must be accounted for. When SearchConfig grows, fail
# with its new field names instead of silently running a different experiment.
_NATIVE_OPTIONS = frozenset(
    {
        "c_puct",
        "fpu_reduction",
        "dirichlet_epsilon",
        "dirichlet_alpha",
        "merge_symmetric_actions",
        "group_root_noise",
        "uniform_group_priors",
        "settlement_samples_per_visit",
    }
)
_REQUIRED_OPTIONS = {
    "root_strategy": ("puct",),
    "interior_strategy": ("puct",),
    "valuation": ("current_mixture",),
    "fpu_mode": ("parent",),
    "after_state_evaluate_all_children": (False,),
    "boundary_samples": (1,),
    "replicas": (1,),
    "action_strategy": ("visits",),
    "target_strategy": ("visits", "legacy"),
}
# These parameters are inactive under the required strategies above.
_INACTIVE_OPTIONS = frozenset(
    {
        "gumbel_candidates",
        "gumbel_scale",
        "completed_q_scale",
        "completed_q_visit_offset",
        "completed_q_rescale",
        "uncertainty_z",
    }
)


def native_options(config):
    values = asdict(config)
    known = _NATIVE_OPTIONS | _REQUIRED_OPTIONS.keys() | _INACTIVE_OPTIONS
    if values.keys() != known:
        raise ValueError(
            f"SearchConfig schema changed; review native support for {sorted(values.keys() ^ known)}"
        )
    unsupported = {
        name: values[name]
        for name, allowed in _REQUIRED_OPTIONS.items()
        if values[name] not in allowed
    }
    if unsupported:
        raise ValueError(
            f"Unsupported native search settings: {unsupported}; use reference search for these experiments"
        )
    return {name: values[name] for name in sorted(_NATIVE_OPTIONS)}


def make_batch(slots, config, iterations):
    require_reference_contract("search")
    return native.Batch(slots, native_options(config), iterations)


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


def search(state, evaluator, iterations, config, rng, *, boundary=None):
    """Diagnostic adapter using the reference evaluator's fixed-seat contract."""
    from .state import unpack

    batch = make_batch(1, config, iterations)
    batch.set(0, pack(state), rng, boundary)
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
