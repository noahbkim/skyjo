"""Neural adapters for the NumPy search and simulation contracts."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from skyjo.engine import game as sj
from skyjo.search.batching import EvaluationRequest, evaluate
from skyjo.search.evaluator import (
    Evaluator,
    Prediction,
    decision_evaluator,
    initial_predictions,
)
from skyjo.search.symmetry import ActionGroups
from skyjo.simulation.decisions import DiagnosticSection, PlayerDecision

from . import batches, skynet
from .model_diagnostics import initial_model_predictions


class LocalPredictor:
    """Encode states and evaluate bounded tensor batches in input order."""

    def __init__(
        self, model: skynet.SkyNet, max_batch_size: int, *, fixed_eval_mode=False
    ):
        # Opt in only for an inference-owned model that will never switch to train.
        self.fixed_eval_mode = fixed_eval_mode
        if fixed_eval_mode:
            model.eval()
        if type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer")
        self.model = model
        self.max_batch_size = max_batch_size

    def with_root_diagnostics(self, state: sj.Skyjo):
        return _RootPredictor(self, state)

    @torch.inference_mode()
    def evaluate(
        self, states: Sequence[sj.Skyjo], *, diagnostic_root: sj.Skyjo | None = None
    ) -> list[Prediction]:
        if not states:
            return []
        if not self.fixed_eval_mode:
            self.model.eval()
        predictions = []
        for start in range(0, len(states), self.max_batch_size):
            selected = states[start : start + self.max_batch_size]
            tensors = batches.to_tensors(
                batches.states_to_batch(selected), device=self.model.device
            )
            output = self.model(
                tensors.spatial_inputs, tensors.non_spatial_inputs, tensors.action_masks
            )
            values = output.value.cpu().numpy()
            policies = torch.softmax(output.policy_logits, dim=-1).cpu().numpy()
            for index, (state, value, policy) in enumerate(
                zip(selected, values, policies, strict=True)
            ):
                player = sj.get_player(state)
                initial = None
                if state is diagnostic_root:
                    initial = initial_model_predictions(
                        output.value,
                        getattr(output, "auxiliary_outputs", {}),
                        player=player,
                        index=index,
                    )
                predictions.append(Prediction(np.roll(value, player), policy, initial))
        return predictions


@dataclass(frozen=True, slots=True)
class _RootPredictor:
    """Decode the initial model table only for the live decision's root state."""

    predictor: LocalPredictor
    root: sj.Skyjo

    def evaluate(self, states: Sequence[sj.Skyjo]) -> list[Prediction]:
        return self.predictor.evaluate(states, diagnostic_root=self.root)


def greedy_policy_action(
    state: sj.Skyjo, policy: np.ndarray, *, group_actions: bool
) -> int:
    """Select as in policy-only play, counting equivalent slots together when configured."""
    groups = ActionGroups.from_state(state, merge=group_actions)
    representatives = np.asarray(groups.representatives)
    mass = groups.aggregate(policy)
    return int(representatives[mass[representatives].argmax()])


class PolicyPlayer:
    """Greedy policy play in the model's action or group probability space."""

    def __init__(self, evaluator: Evaluator, *, group_actions: bool | None = None):
        self.evaluator = evaluator
        if group_actions is None:
            group_actions = (
                isinstance(evaluator, LocalPredictor)
                and evaluator.model.policy_normalization == "groups"
            )
        self.group_actions = group_actions

    def get_action_probabilities(self, state: sj.Skyjo) -> np.ndarray:
        return self.get_decision(state, diagnostics=False).probabilities

    def get_decision(self, state: sj.Skyjo, *, diagnostics=True) -> PlayerDecision:
        return evaluate(self.decision_steps(state, diagnostics=diagnostics))

    def decision_steps(self, state, *, diagnostics=False):
        evaluator = decision_evaluator(self.evaluator, state, diagnostics=diagnostics)
        predictions = yield EvaluationRequest(evaluator, [state])
        prediction = predictions[0]
        legal = np.flatnonzero(sj.actions(state))
        probabilities = np.zeros(sj.MASK_SIZE, dtype=np.float32)
        choice = greedy_policy_action(
            state, prediction.policy, group_actions=self.group_actions
        )
        probabilities[choice] = 1
        return PlayerDecision(
            probabilities,
            (
                initial_predictions(prediction),
                DiagnosticSection(
                    "Model policy (greedy selection)",
                    text="Selection maximizes total probability per symmetry group."
                    if self.group_actions
                    else "Selection maximizes individual action probability.",
                    columns=("Action", "Model prior", "Selection probability"),
                    rows=tuple(
                        (
                            sj.get_action_name(int(action)),
                            float(prediction.policy[action]),
                            float(probabilities[action]),
                        )
                        for action in legal
                    ),
                    row_actions=tuple(map(int, legal)),
                ),
            )
            if diagnostics
            else (),
        )
