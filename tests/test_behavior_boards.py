import hashlib
import json
import random
from collections import defaultdict

import numpy as np
import pytest

from skyjo.analytics.behavior_boards import board_cases
from skyjo.engine import game as sj
from skyjo.simulation.recording import state_to_dict


@pytest.fixture(scope="module")
def cases():
    by_family = defaultdict(list)
    for case in board_cases():
        by_family[case.family].append(case)
    return by_family


def test_opening_choices_see_only_reveals_already_made(cases):
    ranks = defaultdict(set)
    for case in cases["opening"]:
        t = case.tags
        ranks[
            t["chooser"], t["opponent_geometry"], t["discard"], t["opponent_first"]
        ].add(t["first_card"])
        s = case.state
        assert sj.get_top(s) - sj.CARD_0 == t["discard"]
        assert sj.get_finger(s, 0, 0) - sj.CARD_0 == t["first_card"]
        assert sj.get_finger(s, 0, 0, player=1) - sj.CARD_0 == t["opponent_first"]
        assert set(sj.get_actions(s)) == {
            sj.MASK_FLIP_SECOND_BELOW,
            sj.MASK_FLIP_SECOND_RIGHT,
        }
        assert case.events["below"] == (sj.MASK_FLIP_SECOND_BELOW,)
        assert sj.get_facedown_count(s) == 11
        if t["chooser"] == "first":
            assert sj.get_facedown_count(s, player=1) == 11
        else:
            assert sj.get_facedown_count(s, player=1) == 10
            at = (1, 0) if t["opponent_geometry"] == "below" else (0, 1)
            assert sj.get_finger(s, *at, player=1) == sj.CARD_P6
    assert {(chooser, geometry) for chooser, geometry, _, _ in ranks} == {
        ("first", "unplayed"),
        ("second", "below"),
        ("second", "right"),
    }
    assert all(group == set(range(-2, 13)) for group in ranks.values())


def test_draw_sweep_holds_boards_fixed_and_recovers_pre_draw_pool(cases):
    by_game = defaultdict(list)
    for case in cases["draw"]:
        by_game[case.tags["source_game"]].append(case)
    assert len(by_game) == 32
    for group in by_game.values():
        assert {c.tags["incoming"] for c in group} == set(range(-2, 13))
        assert sum(c.tags["draw_probability"] for c in group) == pytest.approx(1.0)
        pools_before = set()
        for case in group:
            s = case.state
            assert sj.validate(s)
            assert sj.get_action(s) == sj.ACTION_FLIP_OR_REPLACE
            assert sj.get_top(s) - sj.CARD_0 == case.tags["incoming"]
            np.testing.assert_array_equal(s.table, group[0].state.table)
            pool = s.deck.copy()
            pool[sj.get_top(s)] += 1
            pools_before.add(tuple(pool))
        assert len(pools_before) == 1


def test_draw_action_categories_agree_with_actual_placements(cases):
    rng = random.Random(1)
    clears_found = 0
    for case in cases["draw"]:
        state, e = case.state, case.events
        assert set(e["flip"]).isdisjoint(e["keep"])
        assert set(e["keep"]) | set(e["flip"]) == set(sj.get_actions(state))
        assert set(e["keep_visible"]).isdisjoint(e["keep_hidden"])
        assert set(e["keep"]) == set(e["keep_visible"]) | set(e["keep_hidden"])
        for action in e["keep"]:
            row, col = divmod(action - sj.MASK_REPLACE, sj.COLUMN_COUNT)
            assert (action in e["keep_hidden"]) == (
                sj.get_finger(state, row, col) == sj.FINGER_HIDDEN
            )
            result = sj.apply_action(state, action, rng=rng)
            cleared = sj.get_finger(result, row, col, player=1) == sj.FINGER_CLEARED
            assert (action in e["keep_clear"]) == cleared
            clears_found += cleared
    assert clears_found > 0


def test_recorded_pair_compares_twelves_and_preserves_actual_search(cases):
    rows = {c.tags["frame"]: c for c in cases["replay"]}
    assert set(rows) == {8, 9, *range(13, 50, 4)}
    assert state_to_dict(sj.take(rows[8].state)) == state_to_dict(rows[9].state)
    assert rows[8].tags["recorded_action"] == sj.MASK_TAKE
    assert rows[9].tags["recorded_action"] in rows[9].events["make_pair"]
    for frame in range(13, 50, 4):
        c = rows[frame]
        assert c.tags["incoming"] == 12 and sj.get_top(c.state) == sj.CARD_P12
        assert (
            sj.get_finger(c.state, 0, 0) == sj.get_finger(c.state, 1, 0) == sj.CARD_P8
        )
        assert c.tags["same_as_recorded"] == (frame == 49)
        assert c.tags["third"] == ("6" if frame == 49 else "hidden")
        actions = [a for event in c.events.values() for a in event]
        assert sorted(actions) == sorted(sj.get_actions(c.state))
    final = rows[49]
    # The canonical hash comes directly from frame 49 of the original recording.
    encoded = json.dumps(
        state_to_dict(final.state), sort_keys=True, separators=(",", ":")
    )
    assert hashlib.sha256(encoded.encode()).hexdigest() == (
        "a45e39f26776be79c8d34d92033b243cc280f62e0d4cf946327b1b5b526847c5"
    )
    assert final.tags["own_hidden"] == 2
    groups = {tuple(g["actions"]): g for g in final.tags["recorded_search"]["groups"]}
    breaking = groups[final.events["break_pair"]]
    assert breaking["visits"] == 196 and breaking["q"] == pytest.approx(0.41247759)
    assert groups[(15,)]["visits"] == 139 and groups[(15,)]["q"] > breaking["q"]
    assert sum(g["visits"] for g in groups.values()) == 512
