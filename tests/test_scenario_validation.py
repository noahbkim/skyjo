"""Cross-check the held-out decisions against public game transitions."""

from collections import Counter
from dataclasses import replace
from math import perm

import numpy as np
import pytest

from experiments.endgame_validation.test_oracle import last_draw
from experiments.scenario_validation import endings, panel, score, tactics
from experiments.skyjo_auxiliary.test_endings import ACTOR, OPPONENT, H, _oracle, _state
from skyjo.engine import game
from skyjo.experiments.replay_pool import reserved_deals


def test_three_hidden_count_doubling_and_negative_clears_use_engine_settlement():
    board = np.array(ACTOR)
    board[0, :2] = H
    deck = np.zeros(15, dtype=int)
    deck[[1, 5, 14]] = [2, 1, 1]
    state = _state(actor=board, counts=deck, prior=(99, 99), ages=(43, 42))
    expected = np.array(
        [_oracle(state, int(a)) for a in np.flatnonzero(game.actions(state))]
    )
    exact = endings.placements(state)
    n = perm(4, 3)
    np.testing.assert_allclose(exact["round"] / n, expected[:, :3])
    np.testing.assert_allclose(exact["margin"] / n, expected[:, 3] * 144)
    np.testing.assert_allclose(exact["game"] / n, expected[:, 4:7])


def test_acquisition_uses_visible_draw_and_separate_objectives():
    state = last_draw((82, 73))
    result = endings.acquisition(state)
    assert "game" not in result
    assert endings.labels(state, "game") is None
    assert "game" in endings.placements(game.take(state))
    terminal = endings.acquisition(last_draw((88, 89)))
    np.testing.assert_array_equal(terminal["game"], [[4, 2, 6], [0, 0, 12]])
    np.testing.assert_array_equal(terminal["round"], result["round"])

    def best(held):
        x = np.array(
            [_oracle(held, int(a)) for a in np.flatnonzero(game.actions(held))]
        )
        return np.array([(x[:, 0] + x[:, 1] / 2).max(), x[:, 3].max() * 144])

    draw = sum(
        prob * best(s) for s, prob in game.chance_outcomes(state, game.MASK_DRAW)
    )
    targets = np.stack([draw, best(game.take(state))])
    np.testing.assert_allclose(
        endings.units("round", result["round"]) / 24, targets[:, 0]
    )
    np.testing.assert_allclose(result["margin"] / 12, targets[:, 1])
    with pytest.raises(ValueError):
        endings.acquisition(game.preordain(state, game.CARD_P2))


def test_gift_requires_a_visible_exchange_and_a_reply_without_a_covering_clear():
    actor = np.array(ACTOR)
    actor[:, 0] = [1, 1, 2]
    other = np.array(OPPONENT)
    other[:, 0] = [2, 2, H]
    state = replace(
        _state(actor=actor, opponent=other, counts=np.ones(15, dtype=int)),
        countdown=None,
    )
    events = list(tactics.opportunities(state))
    # Replacing the two in column zero clears our ones and covers the two.
    cover = game.MASK_REPLACE + 8
    assert ("drawn", 1, [cover]) in events
    assert game.get_top(game.apply_action(state, cover)) == game.CARD_P1
    targets = [game.MASK_REPLACE + i for i in (2, 10)]
    assert ("giveaway", 2, targets) in events
    for action in targets:
        after = game.apply_action(state, action)
        assert game.get_top(after) == game.CARD_P2
        reply = game.take(after)
        cleared = game.apply_action(
            reply, game.MASK_REPLACE + 8, rng=np.random.default_rng(9)
        )
        assert game.get_finger(cleared, 0, 0, player=1) == game.FINGER_CLEARED
    assert not list(tactics.opportunities(replace(state, countdown=1)))


def test_offer_requires_follow_through_and_ties_are_all_optimal():
    policy = np.zeros(28)
    policy[game.MASK_TAKE] = 0.4
    placement = np.zeros(28)
    placement[16:18] = (0.25, 0.75)
    case = {"family": "offer", "moves": [16, 17]}
    action = {
        "choice": 2,
        "policy": policy,
        "after_take": {"choice": 17, "policy": placement},
    }
    assert score.tactical_metrics(case, action) == {
        "chosen_pct": 0,
        "mass_pct": 40,
        "forced_placement_pct": 100,
        "take_pct": 0,
    }
    row = {
        "legal": [16, 17, 18],
        "assignments": 2,
        "labels": {
            "game": {"totals": [[1, 0, 1], [0, 2, 0], [0, 1, 1]], "optimal": [16, 17]}
        },
    }
    metrics = score.exact_metrics(row, action["after_take"], "game")
    assert metrics["optimal_pct"] == metrics["optimal_mass_pct"] == 100
    assert metrics["regret_pp"] == 0
    assert (
        score.exact_metrics(row, {"choice": 18, "policy": placement}, "game")[
            "regret_pp"
        ]
        == 25
    )


def test_frozen_anchors_are_reserved_and_matched_within_deal():
    manifest, cases = panel.load()
    seeds = set(manifest["reserved_deal_seeds"])
    assert len(seeds) == 2816 and seeds <= reserved_deals()
    assert {x["deal_seed"] for x in cases} <= seeds
    counts = Counter()
    grouped = {}
    for row in cases:
        if "labels" in row:
            for key, label in row["labels"].items():
                totals = np.array(label["totals"])
                if key != "margin":
                    assert (totals.sum(axis=1) == row["assignments"]).all()
                u = endings.units(key, totals)
                assert label["optimal"] == np.array(row["legal"])[u == u.max()].tolist()
            continue
        family, face, condition = row["family"], row["rank"], row["condition"]
        counts[family, face, condition] += 1
        if condition == "natural":
            continue
        key = family, row["deal_seed"]
        matched = grouped.setdefault(key, {})
        assert (face, condition) not in matched
        matched[face, condition] = row
    for family in ("offer", "drawn", "giveaway"):
        for face in tactics.RANKS:
            for condition in ("natural", "intact", "split"):
                assert counts[family, face, condition] == 256
    for (family, _), matches in grouped.items():
        assert len({r["anchor"] for r in matches.values()}) == 1
        for face in tactics.sweep_ranks(family):
            a, b = matches[face, "intact"], matches[face, "split"]
            assert a["moves"] == b["moves"]
            if family.endswith("giveaway") and face in (2, 10):
                assert (
                    a["moves"] == matches[2, "intact"]["moves"] and len(a["moves"]) == 1
                )
            for field in ("game", "deck", "countdown", "turn"):
                assert a["state"][field] == b["state"][field]
            x, y = (np.array(v["state"]["cards"]) for v in (a, b))
            side = int(family.endswith("giveaway"))
            assert np.array_equal(x[1 - side], y[1 - side])
            assert (x != y).sum() == 2 and sorted(x[side].flat) == sorted(y[side].flat)
            assert face + 2 in tactics.pairs(x[side])
            assert face + 2 not in tactics.pairs(y[side])
