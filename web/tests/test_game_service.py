"""Playable games use authoritative state across requests, restarts and moderation."""

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from skyjo_web import game_service
from skyjo_web.game_service import GameError, Store

from skyjo.engine import game as sj
from skyjo.simulation import recording
from skyjo.simulation.jobs import GameRandomStreams
from skyjo.simulation.session import GameSession


class TestBot:
    __test__ = False

    def __init__(self, rng):
        self.rng = rng

    def get_action_probabilities(self, state):
        # Exercise both the model's own stream and the session's action sampling.
        probabilities = self.rng.random(sj.MASK_SIZE) * sj.actions(state)
        return probabilities / probabilities.sum()


@pytest.fixture
def store(tmp_path):
    result = Store(tmp_path / "games.sqlite", "test-checkpoint")
    result.init()
    return result


def test_identity_resume_resign_and_moderation(store):
    alice, token = store.register("O’Neil")
    bob, other = store.register("Bobby")
    assert store.player(token) == alice
    assert store.player(other) == bob
    assert store.player("O’Neil") is None
    game = store.start(alice["id"], TestBot)
    assert store.start(alice["id"], TestBot) == game
    assert store.latest(alice["id"]) == game
    with pytest.raises(GameError) as forbidden:
        store.get(bob["id"], game["id"])
    assert forbidden.value.status == 404
    for action in (True, 200, {"score": -99}, "next_round"):
        with pytest.raises(GameError) as illegal:
            store.move(alice["id"], game["id"], 0, action, TestBot)
        assert illegal.value.status == 400
    assert store.active(alice["id"]) == game
    assert store.standings() == []
    resigned = store.resign(alice["id"], game["id"], 0)
    assert resigned["result"] == "loss"
    assert resigned == store.latest(alice["id"])
    assert store.active(alice["id"]) is None
    with pytest.raises(GameError):
        store.resign(alice["id"], game["id"], 0)
    assert store.standings() == [
        {
            "name": "O’Neil",
            "wins": 0,
            "ties": 0,
            "resignations": 1,
            "losses": 1,
            "games": 1,
            "win_rate": 0.0,
        }
    ]
    with pytest.raises(GameError):
        store.moderate(game["id"], True, "")
    store.moderate(game["id"], True, "Assisted game")
    assert store.standings() == []
    assert store.games()[0]["hidden"]
    assert store.export(game["id"])["web"]["reason"] == "Assisted game"
    store.moderate(game["id"], False)
    assert len(store.export(game["id"])["moderation"]) == 2
    assert len(store.games()[0]["match_metadata"]["rules_sha256"]) == 64
    assert store.standings()[0]["games"] == 1
    assert store.start(alice["id"], TestBot)["id"] != game["id"]


@pytest.mark.parametrize("seat", [0, 1])
def test_full_game_matches_uninterrupted_reference_and_replays(
    store, monkeypatch, seat
):
    monkeypatch.setattr(game_service.secrets, "randbelow", lambda _: seat)
    monkeypatch.setattr(game_service.secrets, "randbits", lambda _: 0)
    player, _ = store.register("June")
    game = store.start(player["id"], TestBot)
    bot_rng = GameRandomStreams.from_seed(0).search
    seats = [None, None]
    seats[1 - seat] = TestBot(bot_rng)
    reference = GameSession(seats, seed=0, metadata=[{"name": "A"}, {"name": "B"}])
    chooser = np.random.default_rng(234)
    phases = set()
    while True:
        while not reference.human_turn and not sj.get_round_over(reference.state):
            reference.advance(reference.propose(diagnostics=False))
        state = reference.state
        phases.add(game["phase"])
        assert game["round"] == reference.recording.frames[-1].round_number
        for idx, fixed_seat in enumerate((seat, 1 - seat)):
            assert (
                game["scores"][idx]
                == sj.get_fixed_perspective_game_scores(state)[fixed_seat]
            )
            relative = (fixed_seat - sj.get_player(state)) % 2
            flat = [
                sj.get_finger(state, r, c, relative) for r in range(3) for c in range(4)
            ]
            assert [item for row in game["boards"][idx] for item in row] == [
                "hidden"
                if c == sj.FINGER_HIDDEN
                else "cleared"
                if c == sj.FINGER_CLEARED
                else c - 2
                for c in flat
            ]
        if reference.recording.complete:
            break
        if sj.get_round_over(state):
            action = "next_round"
            reference.advance()
        else:
            assert game["legal_actions"] == list(np.flatnonzero(sj.actions(state)))
            action = int(chooser.choice(game["legal_actions"]))
            reference.advance(action=action)
        # Every request starts from only the durable DB and the frozen opponent.
        fresh = Store(store.path, store.opponent_id)
        if action in (sj.MASK_DRAW, sj.MASK_TAKE):
            game = fresh.human_move(
                player["id"], game["id"], game["revision"], action, {}
            )
        else:
            game = fresh.move(
                player["id"], game["id"], game["revision"], action, TestBot
            )
    assert phases == {"opening", "draw", "drawn", "taken", "round_end", "game_end"}
    assert game["result"] == (
        "tie"
        if game["scores"][0] == game["scores"][1]
        else "win"
        if game["scores"][0] < game["scores"][1]
        else "loss"
    )
    assert store.standings()[0]["games"] == 1
    assert "seed" not in game and "state" not in game and "deck" not in game
    replay = recording.from_dict(store.export(game["id"]))
    assert [(frame.action, sj.hash_skyjo(frame.state)) for frame in replay.frames] == [
        (frame.action, sj.hash_skyjo(frame.state))
        for frame in reference.recording.frames
    ]


def test_failed_replay_write_rolls_back_move_and_stale_requests_cannot_reroll(store):
    player, _ = store.register("Sandy")
    game = store.start(player["id"], TestBot)
    before = store.export(game["id"])
    with store.connection() as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON replay_chunks BEGIN SELECT RAISE(ABORT, 'disk failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        store.move(player["id"], game["id"], 0, 0, TestBot)
    assert store.active(player["id"]) == game
    assert store.export(game["id"]) == before
    with store.connection() as db:
        db.execute("DROP TRIGGER fail")

    gate = threading.Barrier(2)

    def simultaneous(opener):
        gate.wait()
        try:
            return store.move(player["id"], game["id"], 0, opener, TestBot)["revision"]
        except GameError as exc:
            return exc.status

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(simultaneous, [0, 1])) == [1, 409]
    assert store.get(player["id"], game["id"])["revision"] == 1
    recording.from_dict(store.export(game["id"]))


def test_in_progress_game_retains_original_rules_and_release(store, monkeypatch):
    def opponent(rng):
        return TestBot(rng)

    original = {"checkpoint_sha256": "old", "visits": 512, "search": {"temperature": 0}}
    opponent.match_metadata = original
    player, _ = store.register("Chris")
    game = store.start(player["id"], opponent)
    metadata = store.games()[0]["match_metadata"]
    assert metadata == store.export(game["id"])["match_metadata"]
    assert metadata == {"rules_sha256": game_service._rules_hash(), **original}

    opponent.match_metadata = dict(original, visits=16)
    with pytest.raises(GameError, match="original rules and opponent"):
        store.move(player["id"], game["id"], 0, 0, opponent)
    opponent.match_metadata = original
    monkeypatch.setattr(game_service, "_rules_hash", lambda: "changed")
    with pytest.raises(GameError, match="original rules and opponent"):
        store.move(player["id"], game["id"], 0, 0, opponent)
    assert store.latest(player["id"]) == game


def test_simultaneous_joins_share_one_profile_and_both_browser_sessions(store):
    gate = threading.Barrier(2)

    def join(name):
        gate.wait(timeout=5)
        return store.register(name)

    with ThreadPoolExecutor(max_workers=2) as pair:
        first, second = pair.map(join, ["Kris", "ＫＲＩＳ"])
    assert first[0] == second[0]
    assert store.player(first[1]) == store.player(second[1]) == first[0]
