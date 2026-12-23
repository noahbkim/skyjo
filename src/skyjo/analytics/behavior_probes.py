"""Matched public-state probes. Every observation is from the acting player's seat."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import defaultdict

import numpy as np

from skyjo.engine import game
from skyjo.learning import checkpoint
from skyjo.learning.predictor import LocalPredictor, greedy_policy_action
from skyjo.simulation.decisions import validate_probabilities
from skyjo.simulation.recording import state_to_dict

from .behavior_cases import ProbeCase


@dataclasses.dataclass(frozen=True, slots=True)
class ProbeSuite:
    version: int
    sha256: str
    cases: tuple[ProbeCase, ...]


def case_record(case: ProbeCase) -> dict:
    return {
        "id": case.id,
        "family": case.family,
        "block": case.block,
        "tags": case.tags,
        "state": state_to_dict(case.state),
        "events": case.events,
        "search": case.search,
    }


def load_suite() -> ProbeSuite:
    from .behavior_boards import board_cases
    from .behavior_controls import control_cases

    cases = tuple(sorted(board_cases() + control_cases(), key=lambda case: case.id))
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate behavior case ID")
    digest = hashlib.sha256(b"skyjo.behavior.v1\n")
    for case in cases:
        state = case.state
        game.validate(state)
        mask = game.actions(state)
        discards = state.game[game.GAME_DISCARDS : game.GAME_DISCARDS + game.CARD_SIZE]
        if (
            state.players != 2
            or state.pending_card is not None
            or not mask.any()
            or np.any(state.deck < 0)
            or np.any(discards < 0)
        ):
            raise ValueError(f"{case.id}: expected an active public two-player state")
        for actions in case.events.values():
            if len(set(actions)) != len(actions) or any(
                not 0 <= a < game.MASK_SIZE or not mask[a] for a in actions
            ):
                raise ValueError(f"{case.id}: invalid event actions")
        encoded = json.dumps(
            case_record(case), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        digest.update(encoded.encode() + b"\n")
    return ProbeSuite(1, digest.hexdigest(), cases)


def pair_placements(case: ProbeCase, after_take) -> tuple[int, ...]:
    """Place the matching discard beside the original card, in its column."""
    column = case.tags["target_column"]
    rank = game.get_top(after_take)
    actions = game.actions(after_take)
    return tuple(
        action
        for row in range(game.ROW_COUNT)
        if actions[action := game.MASK_REPLACE + row * game.COLUMN_COUNT + column]
        and game.get_finger(after_take, row, column) != rank
    )


def _read_prediction(state, prediction, events, group_actions):
    policy = prediction.policy
    validate_probabilities(state, policy)
    choice = greedy_policy_action(state, policy, group_actions=group_actions)
    metrics = {}
    for name, members in events.items():
        metrics[name] = sum(float(policy[a]) for a in members)
        metrics[f"greedy_{name}"] = float(choice in members)
    return {
        "policy": policy.tolist(),
        "choice": choice,
        "actor_value": float(prediction.value[game.get_player(state)]),
        "metrics": metrics,
    }


def evaluate_model(model, suite: ProbeSuite) -> list[dict]:
    """Evaluate the same masked policies as standalone play, also during fitting."""
    if model.players != 2:
        raise ValueError("Behavior probes require a two-player checkpoint")
    modes = [(module, module.training) for module in model.modules()]
    rng = checkpoint.capture_rng_state()
    try:
        predictor = LocalPredictor(model, max_batch_size=128)
        group_actions = model.policy_normalization == "groups"
        cases = suite.cases
        builds = [case for case in cases if case.family in ("build", "score_build")]
        successors = [game.apply_action(case.state, game.MASK_TAKE) for case in builds]
        placements = {}
        for case, state, prediction in zip(
            builds, successors, predictor.evaluate(successors), strict=True
        ):
            placements[case.id] = _read_prediction(
                state,
                prediction,
                {"place_pair": pair_placements(case, state)},
                group_actions,
            )
        rows = []
        for case, prediction in zip(
            cases, predictor.evaluate([c.state for c in cases]), strict=True
        ):
            row = _read_prediction(case.state, prediction, case.events, group_actions)
            row.update(id=case.id, family=case.family, block=case.block, tags=case.tags)
            if case.id in placements:
                row["after_take"] = placements[case.id]
                metrics = row["metrics"]
                metrics.update(row["after_take"]["metrics"])
                metrics["build_joint"] = metrics["take"] * metrics["place_pair"]
                metrics["greedy_build_joint"] = (
                    metrics["greedy_take"] * metrics["greedy_place_pair"]
                )
            rows.append(row)
        return rows
    finally:
        for module, training in modes:
            module.training = training
        checkpoint.restore_rng_state(rng)


_DIMENSIONS = {
    "build": ("rank", "buried"),
    "abandon": ("rank", "third", "own_hidden", "incoming"),
    "opening": ("chooser", "first_card"),
    "replay": ("stage", "turn"),
    "draw": ("incoming",),
    "score_build": ("maximum", "standing"),
    "score_abandon": ("maximum", "standing"),
    "exact": ("buried",),
}


def summarize(rows: list[dict]) -> list[dict]:
    """Means across the same boards at each named level. Greedy rates use actual choices."""
    cells = defaultdict(list)
    for row in rows:
        family = row["family"]
        tags = tuple((k, row["tags"][k]) for k in _DIMENSIONS[family])
        cells[family, tags].append(row)
    summary = []
    for (family, tags), group in sorted(cells.items()):
        values = {
            key: float(np.mean([row["metrics"][key] for row in group]))
            for key in group[0]["metrics"]
        }
        if family == "draw":
            # Equal weight per opportunity; divide the pooled masses only once.
            values["clear_given_keep"] = (
                values["keep_clear"] / values["keep"] if values["keep"] else None
            )
        if family == "exact":
            values["attainable_max"] = float(
                np.mean([row["tags"]["exact_win"] for row in group])
            )
            values["actor_value"] = float(
                np.mean([row["actor_value"] for row in group])
            )
        for key, value in values.items():
            summary.append(
                {
                    "family": family,
                    "tags": dict(tags),
                    "metric": key,
                    "value": value,
                    "n": len(group),
                }
            )
    return summary


def _move_distribution(row):
    if "after_take" not in row:
        return np.array(row["policy"])
    # Compare whole moves: DRAW, or TAKE followed by each possible placement.
    return np.r_[
        row["policy"][game.MASK_DRAW],
        row["metrics"]["take"] * np.asarray(row["after_take"]["policy"]),
    ]


def score_contrasts(rows: list[dict]) -> list[dict]:
    """Same-board changes in percentage mass and total variation (half L1 distance)."""
    blocks = defaultdict(dict)
    for row in rows:
        if row["family"] in ("score_build", "score_abandon"):
            blocks[row["family"], row["block"]][
                row["tags"]["maximum"], row["tags"]["standing"]
            ] = row
    contrasts = []
    for (family, block), grid in sorted(blocks.items()):
        metric = "build_joint" if family == "score_build" else "break_pair"
        comparisons = [
            (f"behind_minus_ahead_{m}", (m, "ahead"), (m, "behind")) for m in (30, 90)
        ]
        comparisons += [
            (f"late_minus_early_{s}", (30, s), (90, s))
            for s in ("ahead", "tied", "behind")
        ]
        for label, a, b in comparisons:
            left, right = grid[a], grid[b]
            contrasts.append(
                {
                    "family": family,
                    "block": block,
                    "comparison": label,
                    "metric": metric,
                    "delta": right["metrics"][metric] - left["metrics"][metric],
                    "total_variation": float(
                        np.abs(
                            _move_distribution(right) - _move_distribution(left)
                        ).sum()
                        / 2
                    ),
                }
            )
    return contrasts
