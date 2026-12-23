"""Single-seat adapter for playing a frozen model with native search and inference."""

import numpy as np

from skyjo.engine import game as sj
from skyjo.learning.model_diagnostics import initial_model_predictions
from skyjo.search.player import search_diagnostics
from skyjo.search.strategies import NodeView
from skyjo.search.symmetry import ActionGroups, safe_to_merge_actions
from skyjo.simulation.decisions import PlayerDecision

from .inference import Inference
from .search import action_policy, make_batch, native_options
from .state import pack


class NativeSearchPlayer:
    def __init__(
        self, model, iterations, *, config, temperature, rng, boundary_checkpoint=None
    ):
        native_options(config)
        self.inference = Inference(
            model, backend="native", boundary_checkpoint=boundary_checkpoint
        )
        self.iterations = iterations
        self.config = config
        self.temperature = temperature
        self.rng = rng

    def get_action_probabilities(self, game_state):
        return self.get_decision(game_state, diagnostics=False).probabilities

    def get_decision(self, state, *, diagnostics=True):
        batch = make_batch(1, self.config, self.iterations)
        batch.set(0, pack(state), self.rng, self.inference.boundary)
        # The first leaf is the root. Keep its original prediction before search
        # mixes in noise or replaces the priors with a uniform distribution.
        root_values, root_policies, auxiliaries = self.inference.evaluate(
            *batch.advance(), include_auxiliaries=diagnostics
        )
        batch.submit(root_values, root_policies)
        while not batch.done():
            inputs = batch.advance()
            if len(inputs[0]):
                batch.submit(*self.inference(*inputs))

        result = batch.result(0)
        probabilities = action_policy(result, self.temperature)
        target = (
            result["target"]
            if self.config.target_strategy == "visits"
            else probabilities.copy()
        )
        sections = ()
        if diagnostics:
            view = _root_view(state, result, root_values[0], root_policies[0])
            sections = search_diagnostics(
                view,
                initial=initial_model_predictions(
                    root_values, auxiliaries, player=view.player
                ),
                model_policy=root_policies[0],
                action_probabilities=probabilities,
                training_policy=target,
                config=self.config,
                iterations=self.iterations,
                temperature=self.temperature,
                merge_symmetric_actions=self.config.merge_symmetric_actions
                and safe_to_merge_actions(state, 0)
                and result["restarts"] == 0,
                extra_metrics={
                    "Tree nodes": result["nodes"],
                    "Recycling restarts": result["restarts"],
                },
            )
        return PlayerDecision(probabilities, sections, target)


def _root_view(state, result, model_value, model_policy):
    """Read the final tree's partition. Native group statistics live at representatives."""
    group_ids = np.asarray(result["groups"])
    groups = ActionGroups(
        tuple(
            tuple(map(int, np.flatnonzero(group_ids == group)))
            for group in range(group_ids.max() + 1)
        )
    )
    reps = list(groups.representatives)
    visits = result["visits"][reps]
    player = sj.get_player(state)
    return NodeView(
        groups=groups,
        actions=groups.representatives,
        priors=result["priors"][reps],
        model_priors=groups.aggregate(model_policy)[reps],
        visits=visits,
        values=result["values"][reps],
        available=visits > 0,
        player=player,
        state_value=np.asarray(result["value"]),
        model_value=np.roll(model_value, player),
        visit_count=int(visits.sum()),
        is_root=True,
    )
