"""Human-readable model forecasts for a decision before search."""

import numpy as np
import torch

from skyjo.simulation.decisions import DiagnosticSection

from .targets import RAW_ROUND_SCORE_SCALE, ROUND_SCORE_MIN, ROUND_SCORE_RANGE


def initial_model_predictions(
    value: torch.Tensor | np.ndarray,
    auxiliary_outputs: dict[str, torch.Tensor],
    *,
    player: int,
    index: int = 0,
) -> DiagnosticSection:
    """Decode one current-player prediction into points and probabilities by fixed seat."""
    columns = {"Win probability": torch.as_tensor(value[index])}
    if "round_raw_score" in auxiliary_outputs:
        columns["Raw round points"] = (
            auxiliary_outputs["round_raw_score"][index] * RAW_ROUND_SCORE_SCALE
        )
    if "round_doubled" in auxiliary_outputs:
        columns["Doubling probability"] = auxiliary_outputs["round_doubled"][
            index
        ].sigmoid()
    if "round_score" in auxiliary_outputs:
        columns["Charged round points"] = (
            auxiliary_outputs["round_score"][index] * ROUND_SCORE_RANGE
            + ROUND_SCORE_MIN
        )
    by_seat = torch.stack(tuple(columns.values()), dim=1).roll(player, dims=0)
    return DiagnosticSection(
        "Initial model predictions",
        columns=("Seat", *columns),
        rows=tuple((seat, *row) for seat, row in enumerate(by_seat.tolist(), start=1)),
    )
