"""Checks for the matched intervention and independent engine-derived labels."""

import gzip
from collections import defaultdict
from itertools import groupby

import numpy as np
import pytest

from experiments.discard_validation.panel import build
from experiments.discard_validation.score import DATASET, GRID, load_cases
from skyjo.engine import game
from skyjo.experiments.terminal_benchmark import enumerate_one_hidden
from skyjo.simulation.recording import state_from_dict


@pytest.mark.parametrize("grid", [False, True], ids=["v1", "grid"])
def test_rebuilt_sweeps_match_the_frozen_single_intervention(tmp_path, grid):
    rebuilt = tmp_path / "cases.gz"
    build(rebuilt, grid=grid)
    assert gzip.decompress(rebuilt.read_bytes()) == gzip.decompress(
        (GRID if grid else DATASET).read_bytes()
    )
    cases = load_cases(grid=grid)
    assert len({c["id"] for c in cases}) == len(cases)
    piles = slice(game.GAME_DISCARDS, game.GAME_DISCARDS + game.CARD_SIZE)
    for _, block in groupby(cases, key=lambda c: c["block"]):
        levels = {c["level"]: c for c in block}
        steps = sorted(levels.values(), key=lambda c: -c["target_remaining"])
        first = steps[0]
        counts = [c["target_remaining"] for c in steps]
        assert counts[0] > counts[1] > 1 and counts[-2:] == [1, 0]
        assert grid or len(steps) == 4
        if grid:
            assert counts == list(range(first["initial_target_remaining"], -1, -1))
            assert [r["additional_buried"] for r in steps] == list(range(len(steps)))
        for c in steps:
            s = state_from_dict(c["state"], 2)
            base = first["state"]
            assert (
                c["legal_actions"]
                == first["legal_actions"]
                == list(game.get_actions(s))
            )
            assert all(
                c["state"][k] == base[k] for k in base if k not in ("deck", "game")
            )
            base_game = np.array(base["game"])
            delta = s.game[piles] - base_game[piles]
            base_game[piles] += delta
            np.testing.assert_array_equal(base_game, s.game)
            np.testing.assert_array_equal(s.deck, base["deck"] - delta)
            target = np.isin(np.arange(-2, 13), c["target_faces"])
            assert np.all(delta[target] >= 0) and np.all(delta[~target] <= 0)
            assert delta.sum() == 0 and s.deck.sum() == c["unseen"]
            assert s.deck[target].sum() == c["target_remaining"]
            assert s.game[piles][target].sum() == c["target_buried"]


def engine_counts(state, cache):
    """Reweight independently played final reveals by their exact multiplicities."""
    ranks = np.flatnonzero(state.deck)
    # With one final reveal and no recycling, changing multiplicities changes
    # the weights only. Reuse the engine outcomes for an identical rank support.
    key = (
        state.table.tobytes(),
        state.game[: game.GAME_DISCARDS].tobytes(),
        state.game[game.GAME_ACTION :].tobytes(),
        state.turn,
        state.countdown,
        tuple(ranks),
    )
    if key not in cache:
        payoffs = []
        for action in game.get_actions(state):
            credit, ended, _ = enumerate_one_hidden(state, action)
            assert ended.all()
            payoffs.append(credit[:, game.get_player(state)])
        cache[key] = np.array(payoffs)
    return np.column_stack(
        [(cache[key] == value) @ state.deck[ranks].astype(int) for value in (1, 0.5, 0)]
    )


def best_counts(state, cache):
    counts = engine_counts(state, cache)
    return counts[(2 * counts[:, 0] + counts[:, 1]).argmax()]


def test_grid_crosses_each_secondary_axis_on_the_same_board():
    boards = defaultdict(list)
    for c in load_cases(grid=True):
        boards[c["block"].rsplit("-", 1)[0]].append(c)
    for cases in boards.values():
        first = cases[0]
        match first["family"]:
            case "clear_choice":
                field, axis = "other_remaining", set(range(9))
            case "must_clear":
                field, axis = "unseen", {16, 40, 80, 118}
            case _:
                field = "tie_remaining"
                axis = {0, 4, 9} if first["offer"] == "tie" else {0, 5, 10}
        levels = range(first["initial_target_remaining"] + 1)
        assert {(c["target_remaining"], c[field]) for c in cases} == {
            (n, x) for n in levels for x in axis
        }
        base = first["state"]
        for c in cases:
            state = c["state"]
            assert all(state[k] == base[k] for k in base if k not in ("deck", "game"))
            for part in (
                slice(0, game.GAME_DISCARDS),
                slice(game.GAME_DISCARDS + game.CARD_SIZE, None),
            ):
                assert state["game"][part] == base["game"][part]
            if field != "unseen":
                assert c["unseen"] == first["unseen"]


@pytest.mark.parametrize("grid", [False, True], ids=["v1", "grid"])
def test_exact_labels_and_meaning_of_the_target_card(grid):
    cache = {}
    for case in load_cases(grid=grid):
        s = state_from_dict(case["state"], 2)
        target = case["target_action"]
        if case["family"] == "clear_choice":
            for action, remaining in (
                (target, case["target_remaining"]),
                (case["other_action"], case.get("other_remaining", 4)),
            ):
                col = (action - game.MASK_FLIP) % game.COLUMN_COUNT
                chance = sum(
                    p
                    for nxt, p in game.chance_outcomes(s, action)
                    if game.get_cleared_columns(nxt)[1, col]
                )
                assert chance == pytest.approx(remaining / case["unseen"])
            continue

        if s.countdown == 2:
            # One hidden card plus one possible blind draw. Both branches use
            # ordered pairs of distinct physical cards as their denominator.
            draw = sum(
                int(s.deck[r])
                * best_counts(game.draw(game.preordain(s, int(r))), cache)
                for r in np.flatnonzero(s.deck)
            )
            take = (int(s.deck.sum()) - 1) * best_counts(game.take(s), cache)
            expected = np.stack((draw, take))
        else:
            expected = engine_counts(s, cache)
            wins, ties, _ = expected[case["legal_actions"].index(target)]
            assert wins == case["target_remaining"]
            if case["family"] == "must_clear":
                assert (
                    not ties
                    and not np.delete(
                        expected[:, :2], case["legal_actions"].index(target), axis=0
                    ).any()
                )
            else:
                assert ties == s.deck[case["tie_face"] + 2]
        np.testing.assert_array_equal(case["outcome_counts"], expected)
