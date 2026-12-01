"""Small deterministic helpers for gameplay tests."""

import dataclasses
import hashlib
import json

import numpy as np

from skyjo.engine import game as sj


def result_digest(result, rng_state):
    digest = hashlib.sha256(json.dumps(rng_state, sort_keys=True).encode())
    for field in dataclasses.fields(result.summary):
        value = getattr(result.summary, field.name)
        if isinstance(value, np.ndarray):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
        else:
            digest.update(repr(value).encode())
    digest.update(result.action_probabilities.tobytes())
    digest.update(result.training_policy.tobytes())
    digest.update(
        repr([r.effective_merge_symmetric_actions for r in result.roots]).encode()
    )
    return digest.hexdigest()


class NaiveQuickFinishPlayer:
    """A player that plays an action to finish the game as quickly as possible."""

    def get_action_probabilities(
        self, game_state: sj.Skyjo
    ) -> np.ndarray[tuple[int], np.float32]:
        probabilities = np.zeros(sj.MASK_SIZE, dtype=np.float32)
        probabilities[sj.quick_finish_action(game_state)] = 1
        return probabilities
