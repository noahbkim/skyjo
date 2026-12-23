"""Compare public replay decisions against the released site's search opponent."""

import hashlib
from dataclasses import dataclass, replace
from functools import cache
from itertools import batched
from pathlib import Path

import numpy as np

from skyjo.engine import game as sj

from .native_runtime import load_opponent


@dataclass(frozen=True)
class MoveGrade:
    agreement: bool
    gap: float  # AI minus human estimated full-game win credit, including half for a tie.


@cache
def _opponent():
    artifact = Path(__file__).resolve().parents[1] / "model" / "cp13.npz"
    return load_opponent(artifact)(np.random.default_rng(0))


def _search(roots, visits, *, forced=None, merge=True):
    from native_backend.poc.search import make_batch

    player = _opponent()
    config = (
        player.search
        if merge
        else replace(player.search, merge_symmetric_actions=False)
    )
    batch = make_batch(len(roots), config, visits)
    for slot, root in enumerate(roots):
        # Same state, same stream across workers and input order. Both compared
        # branches share a fresh stream independent of the recommendation.
        digest = hashlib.blake2b(
            root.astype("<i2", copy=False).tobytes(), digest_size=8
        )
        seed = int.from_bytes(digest.digest(), "little")
        batch.set(slot, root, np.random.default_rng([seed, int(forced is not None)]))

    if forced is not None:
        _, _, masks = batch.advance()  # First request in every slot is its root.
        choices = (np.arange(len(roots)), forced)
        if not masks[choices].all():
            raise ValueError("Illegal forced root action")
        # For this single evaluation, give the selected group the entire prior
        # and the actor a zero unvisited-action baseline. CP13's noiseless PUCT
        # then spends every visit on that group. Child evaluations are unmodified.
        priors = np.zeros_like(masks)
        priors[choices] = 1
        values = np.zeros((len(roots), 2), dtype=np.float32)
        values[:, 1] = 1
        batch.submit(values, priors)

    while len(batch.done()) < len(roots):
        inputs = batch.advance()
        if len(inputs[0]):
            batch.submit(*player.model.evaluate(*inputs, legal_outputs_only=True))
    results = [batch.result(slot) for slot in range(len(roots))]
    if forced is not None:
        for slot, result in enumerate(results):
            if result["restarts"]:
                # When deck recycling disables symmetry, the backend discards
                # the original root. Repeat with unmerged actions from the start.
                (results[slot],) = _search(
                    [roots[slot]], visits, forced=[forced[slot]], merge=False
                )
    return results


def grade_moves(
    moves: list[tuple[sj.Skyjo, int]], *, branch_visits: int = 256
) -> list[MoveGrade]:
    """Grade each human action using only its public pre-decision state.

    Symmetry-equivalent choices get a zero gap. Otherwise both actions receive
    the same search budget. The signed gap can favor the recorded human action.
    """
    from native_backend.poc.state import pack

    if branch_visits < 1:
        raise ValueError("branch_visits must be positive")
    grades = [MoveGrade(True, 0.0)] * len(moves)
    for start in range(0, len(moves), 32):
        chunk = moves[start : start + 32]
        if any(state.pending_card is not None for state, _ in chunk):
            raise ValueError(
                "Grading requires a public state without a presampled card"
            )
        roots = [pack(state) for state, _ in chunk]
        results = _search(roots, _opponent().visits)
        # Each pair has the human action first and the site recommendation second.
        branches = []
        for offset, ((state, action), result) in enumerate(
            zip(chunk, results, strict=True)
        ):
            groups = result["groups"]
            if not 0 <= action < sj.MASK_SIZE or groups[action] < 0:
                raise ValueError(f"Illegal recorded action {action}")
            recommended = int(np.argmax(result["visits"]))
            if groups[action] != groups[recommended]:
                for choice in (action, recommended):
                    branches.append(
                        (start + offset, roots[offset], choice, sj.get_player(state))
                    )

        for pairs in batched(branches, 32):
            indices, positions, actions, actors = zip(*pairs, strict=True)
            results = _search(positions, branch_visits, forced=actions)
            credits = []
            for result, action, actor in zip(results, actions, actors, strict=True):
                rep = int(np.argmax(result["visits"]))
                if (
                    result["visits"][rep] != branch_visits
                    or result["groups"][rep] != result["groups"][action]
                ):
                    raise RuntimeError(
                        "Search failed to allocate the full forced-action budget"
                    )
                credits.append(float(result["values"][rep, actor]))
            for index, (human, ai) in zip(
                indices[::2], batched(credits, 2), strict=True
            ):
                grades[index] = MoveGrade(False, ai - human)
    return grades
