"""Frozen score-based values for completed rounds, before the next deal."""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from skyjo.engine import game as sj
from skyjo.engine import values as outcome_values
from skyjo.learning.boundary_value import BoundaryValueModel
from skyjo.learning.checkpoint import CHECKPOINT_FORMAT
from skyjo.learning.score_surface import SmoothScoreSurface, StarterScoreSurface

BoundaryModel = BoundaryValueModel | SmoothScoreSurface | StarterScoreSurface


def load_boundary_model(checkpoint: str | Path, players: int) -> BoundaryModel:
    """Load a CPU evaluator once per process and file version."""
    path = Path(checkpoint).resolve()
    stat = path.stat()
    return _load_model(str(path), players, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _load_model(path: str, players: int, modified: int, size: int) -> BoundaryModel:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return model_from_payload(payload, players)


def model_from_payload(payload: dict, players: int) -> BoundaryModel:
    """Recover a frozen CPU head from a decoded board checkpoint or standalone head."""
    if isinstance(payload, dict) and payload.get("format") == CHECKPOINT_FORMAT:
        payload = payload.get("boundary_value")
    if not isinstance(payload, dict) or (
        payload.get("format"),
        payload.get("version"),
    ) != ("skyjo.boundary-value", 1):
        raise ValueError("Expected a version 1 score boundary checkpoint")
    if payload.get("players") != players:
        raise ValueError("Boundary checkpoint player count does not match")
    if payload.get("input_order") != ("next starter first, then cyclic seat order"):
        raise ValueError("Unsupported boundary checkpoint score encoding")
    if payload.get("kind") == SmoothScoreSurface.kind:
        return SmoothScoreSurface.from_payload(payload)
    if payload.get("kind") == StarterScoreSurface.kind:
        return StarterScoreSurface.from_payload(payload)
    if payload.get("score_scale") != 100.0:
        raise ValueError("Unsupported boundary checkpoint score encoding")
    # Construction must not perturb the gameplay/training random stream.
    with torch.random.fork_rng(devices=[]):
        model = BoundaryValueModel(payload["kind"], players, payload["hidden_width"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Boundary checkpoint contains nonfinite weights")
    model.eval().requires_grad_(False)
    return model


@torch.inference_mode()
def fixed_seat_values(model: BoundaryModel, scores, starters) -> np.ndarray:
    """Map fixed-seat totals and next physical starters to fixed-seat win credits."""
    scores, starters = np.asarray(scores), np.asarray(starters)
    if (
        scores.ndim != 2
        or scores.shape[1] != model.players
        or starters.shape != (len(scores),)
        or not np.issubdtype(starters.dtype, np.integer)
        or np.any((starters < 0) | (starters >= model.players))
    ):
        raise ValueError(
            "Expected fixed-seat score rows with one physical starter each"
        )
    if isinstance(model, (SmoothScoreSurface, StarterScoreSurface)):
        return model.fixed_seat_values(scores, starters)
    seats = np.arange(model.players)
    relative = (seats + starters[:, None]) % model.players
    ordered = np.take_along_axis(scores, relative, axis=1)
    credits = model(torch.as_tensor(ordered, dtype=torch.float32)).numpy()
    return np.take_along_axis(
        credits, (seats - starters[:, None]) % model.players, axis=1
    )


@torch.inference_mode()
def predict_completed_rounds(
    model: BoundaryModel | None, states: Sequence[sj.Skyjo]
) -> np.ndarray:
    """Evaluate each sampled ending, retaining terminal mass and absolute seats.

    Completed-state current-player order is next-starter order. The engine's
    score accessor includes the newly charged round exactly once. Full-game
    outcomes bypass the learned model, including fractional credit for ties.
    """
    if not states:
        raise ValueError("At least one completed round is required")
    players = sj.get_player_count(states[0])
    values = np.empty((len(states), players), dtype=np.float32)
    continuing = []
    scores = []
    starters = []
    for index, state in enumerate(states):
        if sj.get_player_count(state) != players or not sj.get_round_over(state):
            raise ValueError("Expected completed rounds with matching player counts")
        if sj.get_game_over(state):
            values[index] = outcome_values.skyjo_to_game_state_value(state)
        else:
            continuing.append(index)
            scores.append(sj.get_fixed_perspective_game_scores(state))
            starters.append(sj.get_player(state))
    if continuing:
        if model is None or model.players != players:
            raise ValueError("Continuing rounds require a matching boundary model")
        values[continuing] = fixed_seat_values(model, scores, starters)
    return values


class ScoreBoundaryEvaluator:
    """Frozen score model supplied by experiment setup, with no search-time I/O."""

    fixed_settlement_value = True

    def __init__(self, model: BoundaryModel | None):
        self.model = model

    def evaluate(self, completed_rounds, rng):
        return predict_completed_rounds(self.model, completed_rounds)
