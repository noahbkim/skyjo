"""A rewind spends a game-wide credit and produces a single, playable history."""

import json
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import test_http
from skyjo_web import game_service
from skyjo_web.game_service import GameError, Store

from skyjo.engine import game as sj
from skyjo.simulation import recording
from skyjo.simulation.jobs import GameRandomStreams

table = test_http.table


def test_two_consecutive_undos_are_private_atomic_and_replay_the_kept_branch(table):
    app, turns = table
    alice = test_http.join(app, "Alice")
    other_device = test_http.join(app, "Alice")
    game = alice.post("/api/game", json={}).json["game"]
    path = f"/api/game/{game['id']}"
    assert not game["can_undo"] and game["undos_remaining"] == 2

    def move(view, action):
        response = alice.post(
            path + "/move", json={"revision": view["revision"], "action": action}
        )
        assert response.status_code == 200
        return response.json["game"]

    base = move(game, sj.MASK_FLIP_SECOND_BELOW)
    base_replay = turns.store.export(game["id"])["frames"]
    drawn = move(base, sj.MASK_DRAW)
    drawn_replay = turns.store.export(game["id"])["frames"]
    after = move(drawn, drawn["legal_actions"][0])
    request = {"revision": after["revision"]}
    assert app.test_client().post(path + "/undo", json=request).status_code == 401
    assert (
        test_http.join(app, "Bob").post(path + "/undo", json=request).status_code == 404
    )
    assert alice.post(path + "/undo", json={"revision": True}).status_code == 400
    assert alice.get("/api/game").json["game"] == after

    gate = threading.Barrier(2)

    def simultaneous(browser):
        gate.wait(timeout=5)
        return browser.post(path + "/undo", json=request)

    with ThreadPoolExecutor(max_workers=2) as pair:
        responses = list(pair.map(simultaneous, [alice, other_device]))
    assert sorted(response.status_code for response in responses) == [200, 409]
    first = alice.get("/api/game").json["game"]
    assert first["phase"] == "drawn" and first["held_card"] == drawn["held_card"]
    assert first["boards"] == drawn["boards"] and first["revision"] > after["revision"]
    assert first["discard_card"] == drawn["discard_card"]
    assert first["last_ai_turn"] == drawn["last_ai_turn"]
    assert first["can_undo"] and first["undos_remaining"] == 1
    assert turns.store.export(game["id"])["frames"] == drawn_replay
    assert alice.post(path + "/undo", json=request).status_code == 409

    second = alice.post(path + "/undo", json={"revision": first["revision"]}).json[
        "game"
    ]
    assert (second["phase"], second["boards"], second["scores"]) == (
        base["phase"],
        base["boards"],
        base["scores"],
    )
    assert second["revision"] > first["revision"] and not second["can_undo"]
    assert second["undos_remaining"] == 0
    replay = turns.store.export(game["id"])
    assert replay["frames"] == base_replay
    assert replay["web"]["undos_used"] == 2
    abandoned, retained = replay["undo_events"]
    assert not abandoned["applies_to_replay"] and retained["applies_to_replay"]
    assert retained["frame_index"] == len(base_replay) - 1

    # A draw can yield the same value. Compare to the recorded reroll stream
    # rather than requiring a new rank in a finite deck.
    before_draw = recording.from_dict(replay).frames[-1].state
    streams = GameRandomStreams.from_seed(retained["seed"])
    with turns.store.connection() as db:
        row = db.execute(
            "SELECT snapshot FROM games WHERE id=?", (game["id"],)
        ).fetchone()
    saved = json.loads(zlib.decompress(row["snapshot"]))
    assert saved["environment"] == streams.environment.bit_generator.state
    assert saved["actions"] == streams.actions.bit_generator.state
    assert saved["bot"] == streams.search.bit_generator.state
    expected = sj.apply_action(before_draw, sj.MASK_DRAW, rng=streams.environment)
    redrawn = move(second, sj.MASK_DRAW)
    assert redrawn["phase"] == "drawn" and redrawn["undos_remaining"] == 0
    future = recording.from_dict(turns.store.export(game["id"])).frames
    assert len(future) == len(base_replay) + 1 and future[-2].action == sj.MASK_DRAW
    assert sj.hash_skyjo(future[-1].state) == sj.hash_skyjo(expected)
    assert (
        alice.post(path + "/undo", json={"revision": redrawn["revision"]}).status_code
        == 409
    )
    assert other_device.get("/api/game").json["game"] == redrawn


class QuickBot:
    def __init__(self, rng):
        self.rng = rng

    def get_action_probabilities(self, state):
        policy = np.zeros(sj.MASK_SIZE)
        policy[sj.quick_finish_action(state)] = 1
        return policy


def advance(store, player, view):
    if view["phase"] == "round_end":
        action = "next_round"
    elif view["phase"] == "opening":
        action = sj.MASK_FLIP_SECOND_BELOW
    elif view["phase"] == "draw":
        action = sj.MASK_DRAW
    else:
        cards = [card for row in view["boards"][0] for card in row]
        action = sj.MASK_REPLACE + cards.index("hidden")
    return store.move(player, view["id"], view["revision"], action, QuickBot)


def started(tmp_path, monkeypatch, seed):
    store = Store(tmp_path / "game.sqlite")
    store.init()
    player = store.register("Quinn")[0]["id"]
    with monkeypatch.context() as patch:
        patch.setattr(game_service.secrets, "randbelow", lambda _: 0)
        patch.setattr(game_service.secrets, "randbits", lambda _: seed)
        game = store.start(player, QuickBot)
    return store, player, game


def test_a_round_can_be_reopened_until_the_next_deal_without_refunding_used_credit(
    tmp_path, monkeypatch
):
    store, player, game = started(tmp_path, monkeypatch, seed=6)
    while game["phase"] != "round_end":
        game = advance(store, player, game)
    assert game["can_undo"] and game["undos_remaining"] == 2
    with monkeypatch.context() as patch:
        patch.setattr(game_service.secrets, "randbits", lambda _: 4)
        reopened = store.undo(player, game["id"], game["revision"])
    assert reopened["round"] == game["round"] and reopened["phase"] == "drawn"
    game = advance(store, player, reopened)
    assert game["phase"] == "round_end" and game["undos_remaining"] == 1
    new_round = advance(store, player, game)
    assert new_round["round"] == game["round"] + 1
    assert not new_round["can_undo"] and new_round["undos_remaining"] == 1
    with pytest.raises(GameError) as rejected:
        store.undo(player, game["id"], new_round["revision"])
    assert rejected.value.status == 409
    game = advance(store, player, new_round)
    restored = Store(store.path).undo(player, game["id"], game["revision"])
    assert restored["round"] == new_round["round"] and restored["undos_remaining"] == 0
    assert restored["boards"] == new_round["boards"]


@pytest.mark.parametrize("finish", [False, True], ids=["resigned", "finished"])
def test_committed_results_stay_in_standings_even_with_unused_undos(
    tmp_path, monkeypatch, finish
):
    store, player, game = started(tmp_path, monkeypatch, seed=0)
    game = advance(store, player, game)
    if finish:
        while game["status"] == "active":
            game = advance(store, player, game)
    else:
        game = store.resign(player, game["id"], game["revision"])
    assert not game["can_undo"] and game["undos_remaining"] == 2
    standings = store.standings()
    assert standings[0]["games"] == 1
    with pytest.raises(GameError) as rejected:
        store.undo(player, game["id"], game["revision"])
    assert rejected.value.status == 409
    assert store.latest(player) == game and store.standings() == standings


def test_existing_database_can_restore_a_held_draw_and_its_previous_discard(
    tmp_path, monkeypatch
):
    store, player, game = started(tmp_path, monkeypatch, seed=4)
    # Advance through opening, draw and placement, so the previous table
    # contained both a held draw and a distinct discard pile.
    game = advance(store, player, game)
    drawn = advance(store, player, game)
    played = advance(store, player, drawn)
    prior_frames = store.export(game["id"])["frames"]
    legacy = {
        k: v for k, v in played.items() if k not in ("can_undo", "undos_remaining")
    }
    with store.connection() as db:
        db.execute(
            "UPDATE games SET view=? WHERE id=?", (json.dumps(legacy), game["id"])
        )
        db.execute("DROP TABLE undo_views")
        db.execute("DROP TABLE undo_events")
    upgraded = Store(store.path)
    upgraded.init()
    cached = upgraded.latest(player)
    assert cached["can_undo"] and cached["undos_remaining"] == 2
    restored = upgraded.undo(player, game["id"], cached["revision"])
    for key in (
        "phase",
        "round",
        "boards",
        "top_card",
        "held_card",
        "discard_card",
        "scores",
    ):
        assert restored[key] == drawn[key]
    assert restored["undos_remaining"] == 1 and restored["can_undo"]
    frames = upgraded.export(game["id"])["frames"]
    assert frames[:-1] == prior_frames[: len(frames) - 1]
    assert frames[-1]["state"] == prior_frames[len(frames) - 1]["state"]
