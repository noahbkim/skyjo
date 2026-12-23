"""Counterfactual move sampling from the saved self-play search target."""

import numpy as np


def alternative_probabilities(
    groups, played: int, training_policy, *, uniform: float = 0.05
) -> np.ndarray:
    """Return probability per legal group after removing the actual move.

    The target distributes each group's visit mass over its equivalent actions.
    Group IDs must be dense from zero with negative IDs for illegal actions.
    A single legal group gives an empty result, so the caller can skip the fork.
    """
    groups = np.asarray(groups)
    visits = np.asarray(training_policy, dtype=np.float64)
    if (
        groups.ndim != 1
        or not np.issubdtype(groups.dtype, np.integer)
        or visits.shape != groups.shape
        or not np.isfinite(visits).all()
        or (visits < 0).any()
        or not np.isclose(visits.sum(), 1, atol=2e-6, rtol=0)
        or not 0 <= uniform <= 1
    ):
        raise ValueError("Invalid search target, action groups or uniform probability")
    legal = groups >= 0
    if not 0 <= played < len(groups) or not legal[played] or visits[~legal].any():
        raise ValueError("Illegal played action or search target")
    ids = groups[legal]
    if ids.max() >= len(ids) or not np.bincount(ids).all():
        raise ValueError("Expected contiguous legal group IDs")
    mass = np.bincount(ids, weights=visits[legal])
    if len(mass) == 1:
        return np.empty(0)
    original = groups[played]
    mass[original] = 0
    flat = np.full(len(mass), 1.0 / (len(mass) - 1))
    flat[original] = 0
    total = mass.sum()
    return flat if total == 0 else (1 - uniform) * mass / total + uniform * flat
