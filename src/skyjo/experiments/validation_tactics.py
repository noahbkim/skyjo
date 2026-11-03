"""Small hypothesis-based tactical panel with root allocation evidence."""

from dataclasses import replace

import numpy as np

from skyjo.engine import game
from skyjo.learning import predictor
from skyjo.search import runner
from skyjo.search.value_player import ValueConfig, ValuePlayer


def evaluate_tactics(model, positions, config, search_config):
    evaluator = predictor.LocalPredictor(model, 512, fixed_eval_mode=True)
    records = []
    for position in positions:
        for mode in ("policy", "value", "learned", "uniform"):
            budgets = (
                config.tactical_budgets if mode in ("learned", "uniform") else (None,)
            )
            seeds = range(config.tactical_seeds) if mode != "policy" else range(1)
            for budget in budgets:
                for offset in seeds:
                    rng = np.random.default_rng((config.seed + offset) % 2**32)
                    root = None
                    if mode == "policy":
                        prior = evaluator.evaluate([position.state])[0].policy
                        probabilities = predictor.PolicyPlayer(
                            evaluator, temperature=0
                        ).get_action_probabilities(position.state)
                    elif mode == "value":
                        probabilities = ValuePlayer(
                            evaluator,
                            config=ValueConfig(
                                boundary_samples=config.boundary_samples
                            ),
                            rng=rng,
                        ).get_action_probabilities(position.state)
                        prior = probabilities
                    else:
                        result = runner.search(
                            position.state,
                            evaluator,
                            budget,
                            config=replace(
                                search_config,
                                dirichlet_epsilon=0.0,
                                uniform_group_priors=mode == "uniform",
                            ),
                            temperature=0.0,
                            rng=rng,
                        )
                        root = result.summary
                        probabilities, prior = (
                            result.action_probabilities,
                            result.training_policy,
                        )
                    action = int(probabilities.argmax())
                    accepted = position.expectation.accepts(action)
                    if not np.isfinite(probabilities).all() or not np.isclose(
                        probabilities.sum(), 1
                    ):
                        raise ValueError("Invalid tactical action probabilities")
                    acceptable = [
                        int(a)
                        for a in np.flatnonzero(game.actions(position.state))
                        if position.expectation.accepts(int(a))
                    ]
                    row = {
                        "position": position.id,
                        "mode": mode,
                        "iterations": budget,
                        "seed": (config.seed + offset) % 2**32,
                        "action": action,
                        "action_name": game.get_action_name(action),
                        "accepted": accepted,
                        "expected_action_support": float(prior[acceptable].sum())
                        if accepted is not None
                        else None,
                        "expectation": {
                            "kind": position.expectation.kind,
                            "actions": position.expectation.actions,
                            "rationale": position.expectation.rationale,
                        },
                    }
                    if root is not None:
                        row["root_actions"] = [
                            {
                                "actions": list(group),
                                "prior": float(root.model_priors[i]),
                                "search_prior": float(root.priors[i]),
                                "visits": int(root.visits[i]),
                                "q": float(root.q[i]) if root.available[i] else None,
                            }
                            for i, group in enumerate(root.groups.members)
                        ]
                        available = np.flatnonzero(root.available)
                        selected = next(
                            i
                            for i, group in enumerate(root.groups.members)
                            if action in group
                        )
                        row["selection_disagrees_with_highest_q"] = bool(
                            len(available)
                            and (
                                not root.available[selected]
                                or root.q[selected] < max(root.q[available]) - 1e-8
                            )
                        )
                        expected = [
                            i
                            for i, group in enumerate(root.groups.members)
                            if any(a in position.expectation.actions for a in group)
                        ]
                        row["unvisited_expected_moves"] = (
                            sum(int(root.visits[i] == 0) for i in expected)
                            if position.expectation.kind == "prefer"
                            else None
                        )
                    records.append(row)
    summary = {}
    for row in records:
        key = f"{row['mode']}/{row['iterations'] or 0}"
        group = summary.setdefault(
            key,
            {
                "accepted": 0,
                "scored": 0,
                "unvisited_expected_moves": 0,
                "selection_q_disagreements": 0,
            },
        )
        if row["accepted"] is not None:
            group["accepted"] += int(row["accepted"])
            group["scored"] += 1
        group["unvisited_expected_moves"] += row.get("unvisited_expected_moves") or 0
        group["selection_q_disagreements"] += int(
            row.get("selection_disagrees_with_highest_q", False)
        )
    return {
        "summary": summary,
        "positions": records,
        "interpretation": "Annotated tactical hypotheses, not full-game optima. Uniform priors apply throughout the tree over symmetry groups; values are unchanged.",
    }
