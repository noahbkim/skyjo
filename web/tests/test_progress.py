"""Show completed no-progress turns, their trigger, and the actual score penalty."""

import json
import random

import pytest
from skyjo_web.game_service import Store
from skyjo_web.progress import round_progress

from skyjo.engine import game as sj
from skyjo.simulation.player import RandomPlayer


def new_round(rng):
    return sj.start_round(sj.new(players=2, rng=rng), rng=rng)


def replace_slot(state, slot, rng):
    state = sj.apply_action(state, sj.MASK_TAKE, rng=rng)
    return sj.apply_action(state, sj.MASK_REPLACE + slot, rng=rng)


@pytest.mark.parametrize(
    "last_slot", [0, 1], ids=["both-stall", "final-player-reveals"]
)
def test_twenty_completed_turns_warn_before_the_twenty_first_starts_final_turn(
    last_slot,
):
    rng = random.Random(43)
    state = new_round(rng)
    assert round_progress(state, 0)["last_revealer"] is None
    state = sj.apply_action(state, sj.MASK_FLIP_SECOND_BELOW, rng)
    assert round_progress(state, 0)["last_revealer"] == "human"
    state = sj.apply_action(state, sj.MASK_FLIP_SECOND_BELOW, rng)
    for _ in range(2 * sj.NO_PROGRESS_TURN_THRESHOLD):
        state = replace_slot(state, 0, rng)
    before = round_progress(state, 0)
    assert before == {
        "limit": 20,
        "turns_without_reveal": [20, 20],
        "last_revealer": "ai",
        "closer": None,
        "ending_reason": None,
        "doubled": None,
    }
    state = sj.apply_action(state, sj.MASK_TAKE, rng)
    assert round_progress(state, 0) == before
    reset = sj.apply_action(state, sj.MASK_REPLACE + 1, rng)
    assert round_progress(reset, 0)["turns_without_reveal"] == [0, 20]
    assert round_progress(reset, 0)["ending_reason"] is None

    state = sj.apply_action(state, sj.MASK_REPLACE, rng)
    closing = round_progress(state, 0)
    assert closing["turns_without_reveal"] == [21, 20]
    assert (closing["closer"], closing["ending_reason"]) == ("human", "no_progress")
    state = replace_slot(state, last_slot, rng)
    assert sj.get_round_over(state)
    final = round_progress(state, 0)
    assert (final["closer"], final["ending_reason"]) == ("human", "no_progress")
    assert final["doubled"] == [True, last_slot == 0]
    assert final["turns_without_reveal"] == [21, 21 if last_slot == 0 else 0]
    assert round_progress(state, 1)["doubled"] == list(reversed(final["doubled"]))


def test_normal_closer_and_setup_reveal_identity_when_second_seat_opens_next_round():
    rng = random.Random(2)
    state = new_round(rng)
    for _ in range(2):
        state = sj.apply_action(state, sj.MASK_FLIP_SECOND_BELOW, rng)
    while state.countdown is None:
        if sj.get_player(state) == 0:
            state = replace_slot(state, 0, rng)
        else:
            state = sj.apply_action(state, sj.quick_finish_action(state), rng)
    progress = round_progress(state, 0)
    assert (progress["closer"], progress["ending_reason"]) == ("ai", "all_revealed")
    state = replace_slot(state, 0, rng)
    final = round_progress(state, 0)
    assert (final["closer"], final["ending_reason"]) == ("ai", "all_revealed")
    assert final["last_revealer"] == "ai"  # Final automatic flips do not count.
    state = sj.start_next_round(state, rng)
    assert sj.get_player(state) == 1
    assert round_progress(state, 0)["last_revealer"] is None
    state = sj.apply_action(state, sj.MASK_FLIP_SECOND_RIGHT, rng)
    assert list(sj.get_last_revealed_turns(state)) == [1, 1]
    assert round_progress(state, 0)["last_revealer"] == "ai"
    assert round_progress(state, 1)["last_revealer"] == "human"


def test_pre_upgrade_table_displays_progress_and_can_resign_without_another_move(
    tmp_path,
):
    store = Store(tmp_path / "game.sqlite3")
    store.init()
    player, _ = store.register("Ana")
    game = store.start(player["id"], lambda _: RandomPlayer())
    expected = game.pop("progress")
    with store.connection() as db:
        db.execute("UPDATE games SET view=? WHERE id=?", (json.dumps(game), game["id"]))
    assert store.latest(player["id"])["progress"] == expected
    assert store.get(player["id"], game["id"])["progress"] == expected
    assert store.active(player["id"])["progress"] == expected
    assert (
        store.resign(player["id"], game["id"], game["revision"])["progress"] == expected
    )
