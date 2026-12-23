"""Cross-check probe measurements against hand-calculated probabilities."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from skyjo.analytics.behavior_probes import evaluate_model, load_suite, score_contrasts
from skyjo.engine import game
from skyjo.experiments.behavior_diagnostics import search_panel


class FixedPolicy(torch.nn.Module):
    players = 2
    device = "cpu"
    policy_normalization = "actions"

    def forward(self, boards, context, mask):
        # DRAW has weight 1 and TAKE 3. All legal placement slots have weight 1.
        logits = torch.zeros_like(mask).masked_fill(~mask.bool(), -torch.inf)
        logits[:, game.MASK_TAKE] += np.log(3)
        return SimpleNamespace(
            policy_logits=logits,
            value=torch.tensor([0.8, 0.2]).expand(len(boards), 2),
        )


def test_pinned_panel_and_two_decision_probability():
    suite = load_suite()
    # Changing any state, event definition, search subset, or source requires
    # deliberate review of the frozen baseline.
    assert (
        suite.sha256
        == "e2a33459683d9d7dcb51077a11d30dc856b3a3fe989672ec6eecee5e0d4401b2"
    )
    build = next(c for c in suite.cases if c.family == "build")
    final = next(c for c in suite.cases if c.family == "exact")
    assert game.get_player(final.state) == 1
    model = FixedPolicy()
    first, last = evaluate_model(
        model, dataclasses.replace(suite, cases=(build, final))
    )
    assert first["metrics"]["take"] == pytest.approx(0.75)
    assert first["metrics"]["place_pair"] == pytest.approx(2 / 12)
    assert first["metrics"]["build_joint"] == pytest.approx(0.75 * 2 / 12)
    assert last["actor_value"] == pytest.approx(0.8)
    assert model.training


def test_search_reports_group_visits_and_acting_seat_value():
    suite = load_suite()
    final = next(
        c for c in suite.cases if c.family == "exact" and c.tags["buried"] == 8
    )
    (trial,) = search_panel(
        FixedPolicy(),
        dataclasses.replace(suite, cases=(final,)),
        "test",
        iterations=128,
        seeds=(3,),
    )
    groups = trial["groups"]
    assert trial["actor"] == 1 and trial["exact_win"] == 0
    assert sum(group["prior"] for group in groups) == pytest.approx(1)
    assert sum(group["visits"] for group in groups) == 128
    assert sum(group["selected"] for group in groups) == 1
    assert (
        trial["selected"] in max(groups, key=lambda group: group["visits"])["actions"]
    )
    assert all(group["q"] == pytest.approx(0) for group in groups if group["visits"])


def test_score_distance_includes_conditional_placement_and_direction():
    # On the late/behind board the player still takes every time, but shifts
    # 60 percentage points between destinations.
    rows = []
    for maximum in (30, 90):
        for standing in ("ahead", "tied", "behind"):
            p = 0.8 if maximum == 90 and standing == "behind" else 0.2
            rows.append(
                {
                    "block": "pair",
                    "family": "score_build",
                    "tags": {"maximum": maximum, "standing": standing},
                    "metrics": {"take": 1.0, "build_joint": p},
                    "policy": [0, 0, 0, 1],
                    "after_take": {"policy": [p, 1 - p]},
                }
            )
    comparisons = {row["comparison"]: row for row in score_contrasts(rows)}
    for name in ("behind_minus_ahead_90", "late_minus_early_behind"):
        assert comparisons[name]["delta"] == pytest.approx(0.6)
        assert comparisons[name]["total_variation"] == pytest.approx(0.6)
    assert comparisons["behind_minus_ahead_30"]["total_variation"] == 0
