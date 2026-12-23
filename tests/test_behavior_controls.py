from collections import defaultdict
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from skyjo.analytics.behavior_controls import control_cases
from skyjo.engine import game
from skyjo.experiments.terminal_benchmark import enumerate_one_hidden


def test_build_depletion_swaps_only_target_and_donor_counts():
    blocks = defaultdict(list)
    for case in control_cases():
        if case.family == "build":
            blocks[case.block].append(case)
    assert {case.tags["rank"] for variants in blocks.values() for case in variants} == {
        8,
        10,
    }
    for variants in blocks.values():
        baseline = next(case.state for case in variants if case.tags["buried"] == 0)
        assert {case.tags["buried"] for case in variants} == {0, 2, 5, 8}
        for case in variants:
            state, tags = case.state, case.tags
            rank, donor, buried = tags["rank"] + 2, tags["donor"] + 2, tags["buried"]
            assert game.get_top(state) == rank
            assert game.get_action(state) == game.ACTION_DRAW_OR_TAKE
            assert state.table[0, :, tags["target_column"], rank].sum() == 1
            assert state.deck[rank] == 8 - buried
            delta = np.zeros(game.CARD_SIZE, dtype=int)
            delta[rank], delta[donor] = buried, -buried
            expected = baseline.game.copy()
            expected[game.GAME_DISCARDS : game.GAME_DISCARDS + game.CARD_SIZE] += delta
            np.testing.assert_array_equal(state.game, expected)
            np.testing.assert_array_equal(state.deck, baseline.deck - delta)
            np.testing.assert_array_equal(state.table, baseline.table)


def test_abandonment_partitions_observable_choices_for_each_board_condition():
    cases = [c for c in control_cases() if c.family == "abandon"]
    assert {
        (c.tags["third"], c.tags["incoming"], c.tags["own_hidden"]) for c in cases
    } == set(product(("hidden", "visible"), (2, 11), (2, 6)))
    for case in cases:
        state, tags, events = case.state, case.tags, case.events
        assert game.get_facedown_count(state) == tags["own_hidden"]
        assert game.get_top(state) == tags["incoming"] + 2
        column = tags["target_column"]
        assert (state.table[0, :, column, game.FINGER_HIDDEN].sum() == 1) == (
            tags["third"] == "hidden"
        )
        expected_break = {
            game.MASK_REPLACE + row * game.COLUMN_COUNT + column
            for row in range(game.ROW_COUNT)
            if game.get_finger(state, row, column) == tags["rank"] + 2
        }
        assert len(expected_break) == 2 and set(events["break_pair"]) == expected_break
        assert all(game.MASK_FLIP <= a < game.MASK_REPLACE for a in events["flip"])
        assert all(a >= game.MASK_REPLACE for a in events["elsewhere"])
        assert sorted(a for group in events.values() for a in group) == list(
            game.get_actions(state)
        )


def test_score_sweep_changes_only_scores_in_current_player_order():
    blocks = defaultdict(list)
    for case in control_cases():
        if case.family.startswith("score_"):
            blocks[case.block].append(case)
    assert {case.family for variants in blocks.values() for case in variants} == {
        "score_build",
        "score_abandon",
    }
    for variants in blocks.values():
        reference = variants[0].state
        assert {(c.tags["maximum"], c.tags["standing"]) for c in variants} == set(
            product((30, 90), ("ahead", "tied", "behind"))
        )
        for case in variants:
            state = case.state
            scores = game.get_game_scores(state)
            assert max(scores) == case.tags["maximum"]
            assert (
                scores[0] - scores[1]
                == {"ahead": -20, "tied": 0, "behind": 20}[case.tags["standing"]]
            )
            rest = state.game.copy()
            score_slice = slice(game.GAME_SCORES, game.GAME_SCORES + state.players)
            rest[score_slice] = reference.game[score_slice]
            assert game.hash_skyjo(replace(state, game=rest)) == game.hash_skyjo(
                reference
            )


def test_exact_control_wins_only_on_a_ten_after_flipping():
    exact = [case for case in control_cases() if case.family == "exact"]
    assert {case.tags["buried"] for case in exact} == {0, 2, 5, 8}
    for case in exact:
        state = case.state
        (flip,) = case.events["flip_to_win"]
        actor = game.get_player(state)
        ranks = np.flatnonzero(state.deck)
        assert state.deck.sum() == 118
        for action in game.get_actions(state):
            credit, ended, weights = enumerate_one_hidden(state, action)
            assert ended.all()
            expected = (ranks == game.CARD_P10) & (action == flip)
            np.testing.assert_array_equal(credit[:, actor], expected)
            reference = (8 - case.tags["buried"]) / 118 if action == flip else 0
            assert np.dot(credit[:, actor], weights) == pytest.approx(reference)
        assert case.tags["exact_win"] == (8 - case.tags["buried"]) / 118
