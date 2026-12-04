"""NumPy contracts shared by search and its supplied evaluators."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from skyjo.engine import game as sj
from skyjo.engine import values
from skyjo.simulation.decisions import DiagnosticSection


@dataclass(frozen=True, slots=True)
class Prediction:
    """Fixed-seat values, legal-action probabilities and optional root diagnostics."""

    value: np.ndarray
    policy: np.ndarray
    initial_model: DiagnosticSection | None = None


def initial_predictions(prediction: Prediction) -> DiagnosticSection:
    """Show the evaluator's root forecasts in fixed seat order."""
    return getattr(prediction, "initial_model", None) or DiagnosticSection(
        "Initial model predictions",
        columns=("Seat", "Win probability"),
        rows=tuple(
            (seat, float(value)) for seat, value in enumerate(prediction.value, start=1)
        ),
    )


class Evaluator(Protocol):
    def evaluate(self, states: Sequence[sj.Skyjo]) -> list[Prediction]:
        """Evaluate states in input order, returning an empty list for no states."""
        ...


def decision_evaluator(
    evaluator: Evaluator, state: sj.Skyjo, *, diagnostics: bool
) -> Evaluator:
    """Opt a single decision into model diagnostics when the evaluator supports them."""
    if diagnostics and hasattr(evaluator, "with_root_diagnostics"):
        return evaluator.with_root_diagnostics(state)
    return evaluator


class BoundaryEvaluator(Protocol):
    def evaluate(
        self, completed_rounds: Sequence[sj.Skyjo], rng: np.random.Generator
    ) -> np.ndarray:
        """Return one fixed-seat value per completed round, including exact ties."""
        ...


@dataclass(frozen=True, slots=True)
class NextDealEvaluator:
    """Bootstrap continuing rounds from a fresh deal; terminal values are exact."""

    evaluator: Evaluator

    def evaluate(self, completed_rounds, rng):
        from .batching import evaluate

        return evaluate(self.evaluate_steps(completed_rounds, rng))

    def evaluate_steps(self, completed_rounds, rng):
        from .batching import EvaluationRequest

        result = np.empty(
            (len(completed_rounds), completed_rounds[0].players), dtype=np.float32
        )
        indices, deals = [], []
        for index, state in enumerate(completed_rounds):
            if sj.get_game_over(state):
                result[index] = values.skyjo_to_game_state_value(state)
            else:
                indices.append(index)
                deals.append(sj.start_next_round(state, rng=rng))
        predictions = (yield EvaluationRequest(self.evaluator, deals)) if deals else []
        for index, prediction in zip(indices, predictions, strict=True):
            result[index] = prediction.value
        return result
