"""Only public card outcomes appear in the AI's ordered, persistent turn recap."""

import json
from dataclasses import replace

import numpy as np
import pytest
from skyjo_web.game_service import Store
from skyjo_web.playback import play_ai_turn, table_picture

from skyjo.engine import game as sj
from skyjo.simulation import recording
from skyjo.simulation.session import GameSession


class Scripted:
    def __init__(self, actions):
        self.actions = iter(actions)

    def get_action_probabilities(self, state):
        probabilities = np.zeros(sj.MASK_SIZE)
        probabilities[next(self.actions)] = 1
        return probabilities


def game_at_draw(human_seat, ai_actions, countdown=None):
    # Current player (the AI) has two visible fours in column one.
    state = sj.new(players=2, top=sj.CARD_P4)
    for row in (0, 1):
        state.table[0, row, 0] = 0
        state.table[0, row, 0, sj.CARD_P4] = 1
        state.deck[sj.CARD_P4] -= 1
    state.game[sj.GAME_ACTION : sj.GAME_ACTION + sj.ACTION_SIZE] = 0
    state.game[sj.GAME_ACTION + sj.ACTION_DRAW_OR_TAKE] = 1
    state = replace(state, turn=1 - human_seat, countdown=countdown)
    # Preordain only the next stochastic action: a zero is drawn/displaced.
    state = sj.preordain(state, sj.CARD_0)
    players = [None, None]
    players[1 - human_seat] = Scripted(ai_actions)
    session = GameSession(players, seed=23, metadata=[{"name": "A"}, {"name": "B"}])
    session.recording.frames = [recording.make_frame(state, 1)]
    return session


@pytest.mark.parametrize("human_seat", [0, 1])
def test_hidden_replacement_is_exposed_before_the_matching_column_clears(human_seat):
    session = game_at_draw(human_seat, [sj.MASK_TAKE, sj.MASK_REPLACE + 8])
    recap = play_ai_turn(session, human_seat, 9)
    assert recap["revision"] == 9
    assert recap["before"]["boards"][1][2][0] == "hidden"
    take, swap, clear = recap["steps"]
    assert [take["kind"], swap["kind"], clear["kind"]] == ["take", "replace", "clear"]
    assert take["after"]["held_card"] == 4 and take["after"]["discard_card"] is None
    assert swap["cell"] == [2, 0] and swap["seat"] == 1
    assert swap["after"]["boards"][1][2][0] == 4
    assert swap["after"]["discard_card"] == 0
    assert "Placed 4" in swap["text"] and "discarded 0" in swap["text"]
    assert clear["column"] == 0 and clear["after"]["discard_card"] == 4
    assert [row[0] for row in clear["after"]["boards"][1]] == ["cleared"] * 3
    assert clear["after"] == table_picture(session.state, human_seat)
    assert clear["after"]["boards"][0] == recap["before"]["boards"][0]


def test_draw_hides_rank_until_discard_and_round_end_reveals_both_boards():
    session = game_at_draw(0, [sj.MASK_DRAW, sj.MASK_FLIP + 8], countdown=2)
    recap = play_ai_turn(session, 0, 1)
    draw, flip, *ending = recap["steps"]
    assert draw["kind"] == "draw" and draw["after"]["held_card"] == "hidden"
    assert (
        draw["after"]["discard_card"] == 4
        and draw["after"]["draw_count"] == recap["before"]["draw_count"] - 1
    )
    assert "0" not in draw["text"]
    assert flip["kind"] == "flip" and "Discarded 0" in flip["text"]
    assert flip["after"]["discard_card"] == 0 and isinstance(
        flip["after"]["boards"][1][2][0], int
    )
    assert flip["after"]["boards"][0] == recap["before"]["boards"][0]
    assert ending[-1]["kind"] == "round_end"
    assert ending[-1]["after"] == table_picture(session.state, 0)
    assert "hidden" not in json.dumps(ending[-1]["after"]["boards"])


def test_last_turn_survives_human_only_actions_and_upgrades_legacy_views(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("secrets.randbelow", lambda _: 1)
    monkeypatch.setattr("secrets.randbits", lambda _: 0)
    store = Store(tmp_path / "game.sqlite3", "test")
    store.init()
    player, _ = store.register("Ada")
    i = player["id"]

    # Each new invocation may start at another phase. Use a phase-aware bot.
    class Simple:
        def get_action_probabilities(self, state):
            probabilities = np.zeros(sj.MASK_SIZE)
            probabilities[sj.quick_finish_action(state)] = 1
            return probabilities

    def bot(_):
        return Simple()

    view = store.start(i, bot)
    assert view["last_ai_turn"]["steps"][0]["kind"] == "opening"
    view = store.move(i, view["id"], view["revision"], view["legal_actions"][0], bot)
    assert view["phase"] == "draw" and view["last_ai_turn"]
    previous = view["last_ai_turn"]
    drawn = store.human_move(i, view["id"], view["revision"], sj.MASK_DRAW, {})
    assert drawn["last_ai_turn"] == previous
    assert store.latest(i) == drawn
    assert (
        drawn["discard_card"] == view["top_card"]
        and drawn["held_card"] == drawn["top_card"]
    )
    assert drawn["last_ai_turn"]["revision"] < drawn["revision"]
    swapped = store.move(
        i, drawn["id"], drawn["revision"], drawn["legal_actions"][0], bot
    )
    assert (
        swapped["phase"] == "draw"
        and swapped["last_ai_turn"]["revision"] == swapped["revision"]
    )
    legacy = swapped.copy()
    legacy.pop("last_ai_turn")
    legacy.pop("held_card")
    legacy.pop("discard_card")
    legacy["ai_moves"] = ["Drew a card."]
    with store.connection() as db:
        db.execute(
            "UPDATE games SET view=? WHERE id=?", (json.dumps(legacy), legacy["id"])
        )
    taken = store.human_move(i, legacy["id"], legacy["revision"], sj.MASK_TAKE, {})
    assert taken["ai_moves"] == legacy["ai_moves"] and taken["last_ai_turn"] is None
    assert taken["held_card"] == legacy["top_card"] and taken["discard_card"] is None
    moved = store.move(
        i, taken["id"], taken["revision"], taken["legal_actions"][0], bot
    )
    assert moved["last_ai_turn"]["revision"] == moved["revision"]
