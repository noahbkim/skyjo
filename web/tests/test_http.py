"""Exercise accountless score integrity at the HTTP boundary and queue admission."""

from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from queue import Queue

import pytest
from skyjo_web.game_service import Store
from skyjo_web.server import create_app
from skyjo_web.turns import Busy, TurnQueue

from skyjo.simulation.player import RandomPlayer

INVITE = "private-fixture-invite-for-the-group"
OWNER = "private-fixture-owner-for-moderation"


class InlineTurns:
    def __init__(self, store):
        self.store = store
        self.match_metadata = {}

    def run(self, command, player, *args):
        def opponent(_rng):
            return RandomPlayer()

        if command == "start":
            return self.store.start(player, opponent)
        return self.store.move(player, *args, opponent)


@pytest.fixture
def table(tmp_path):
    store = Store(tmp_path / "game.sqlite3")
    store.init()
    turns = InlineTurns(store)
    app = create_app(
        store, turns, origin="https://skyjo.test", invite=INVITE, owner=OWNER
    )
    app.config.update(
        TESTING=True, SERVER_NAME="skyjo.test", PREFERRED_URL_SCHEME="https"
    )
    return app, turns


def join(app, name):
    browser = app.test_client()
    response = browser.post("/api/join", json={"invite": INVITE, "name": name})
    assert response.status_code == 200
    return browser


def test_player_identity_and_results_belong_to_the_server(table):
    app, _ = table
    guest = app.test_client()
    assert guest.get("/api/standings").status_code == 401
    assert guest.post("/api/join", json={"name": "Alice"}).status_code == 403
    assert guest.post("/api/game", json={"name": "Alice"}).status_code == 401
    alice = join(app, "Alice")
    bob = join(app, "Bob")
    game = alice.post("/api/game", json={}).json["game"]
    path = f"/api/game/{game['id']}"
    fields = {"revision": 0, "result": "win", "scores": [0, 200], "name": "Bob"}
    assert bob.post(path + "/resign", json=fields).status_code == 404
    assert bob.get(f"/api/admin/games/{game['id']}/replay").status_code == 403
    assert alice.post(path + "/move", json=fields).status_code == 400
    assert alice.get("/api/game").json["game"] == game
    assert alice.get("/api/standings").json["standings"] == []

    # Simulate losing the response after sending a valid move.
    move = {"action": game["legal_actions"][0], "revision": game["revision"]}
    alice.post(path + "/move", json=move)
    assert alice.post(path + "/move", json=move).status_code == 409
    updated = alice.get("/api/game").json["game"]
    assert updated["revision"] == game["revision"] + 1
    assert (
        alice.post(path + "/resign", json={"revision": game["revision"]}).status_code
        == 409
    )
    claimed = alice.post(
        path + "/resign", json={**fields, "revision": updated["revision"]}
    )
    if (
        claimed.status_code == 400
    ):  # Rejecting surplus fields also preserves the result.
        assert alice.get("/api/game").json["game"] == updated
        resigned = alice.post(path + "/resign", json={"revision": updated["revision"]})
    else:
        resigned = claimed
    assert resigned.status_code == 200
    assert resigned.json["game"]["result"] == "loss"
    standings = alice.get("/api/standings").json["standings"]
    assert [(row["name"], row["games"], row["wins"]) for row in standings] == [
        ("Alice", 1, 0)
    ]


def test_rejoining_by_name_shares_the_saved_game_and_scores_across_browsers(table):
    app, _ = table
    first = join(app, "Renée")
    original = first.get("/api/me").json["player"]
    old = first.post("/api/game", json={}).json["game"]
    first.post(f"/api/game/{old['id']}/resign", json={"revision": old["revision"]})
    board = first.post("/api/game", json={}).json["game"]

    second = app.test_client()
    # Full-width uppercase plus surrounding spaces resolves to the first spelling.
    name = "  ＲＥＮÉＥ  "
    assert (
        second.post("/api/join", json={"invite": "wrong", "name": name}).status_code
        == 403
    )
    assert second.get("/api/game").status_code == 401
    joined = second.post("/api/join", json={"invite": INVITE, "name": name})
    assert joined.status_code == 200 and joined.json["player"] == original
    assert original["name"] == "Renée"
    assert second.get("/api/game").json["game"] == board
    advanced = second.post(
        f"/api/game/{board['id']}/move",
        json={"revision": board["revision"], "action": board["legal_actions"][0]},
    ).json["game"]
    assert first.get("/api/game").json["game"] == advanced
    standings = second.get("/api/standings").json["standings"]
    assert [(r["name"], r["games"], r["losses"]) for r in standings] == [
        ("Renée", 1, 1)
    ]


def test_cross_origin_writes_and_player_moderation_are_refused(table):
    app, _ = table
    player = join(app, "Jane")
    game = player.post("/api/game", json={}).json["game"]
    path = f"/api/game/{game['id']}/resign"
    for headers in (
        {"Origin": "https://another.test"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        assert (
            player.post(path, json={"revision": 0}, headers=headers).status_code == 403
        )
    assert player.post(path, data={"revision": 0}).status_code == 415
    assert player.get("/api/game").json["game"] == game
    assert player.post(path, json={"revision": 0}).status_code == 200

    moderate = f"/api/admin/games/{game['id']}/moderate"
    request = {"hidden": True, "reason": "Owner reviewed the game"}
    assert player.post(moderate, json=request).status_code == 403
    admin = app.test_client()
    assert admin.post("/api/admin/login", json={"secret": INVITE}).status_code == 403
    assert admin.post("/api/admin/login", json={"secret": OWNER}).status_code == 200
    assert admin.post(moderate, json=request).status_code == 200
    assert player.get("/api/standings").json["standings"] == []
    assert admin.post("/api/admin/logout", json={}).status_code == 200
    assert admin.get("/api/admin/export").status_code == 403


def test_busy_move_can_be_retried_at_its_original_revision(table, monkeypatch):
    app, turns = table
    player = join(app, "Jules")
    game = player.post("/api/game", json={}).json["game"]
    path = f"/api/game/{game['id']}/move"
    move = {"revision": game["revision"], "action": game["legal_actions"][0]}

    def busy(*_args):
        raise Busy()

    with monkeypatch.context() as patch:
        patch.setattr(turns, "run", busy)
        response = player.post(path, json=move)
        assert response.status_code == 503
        assert int(response.headers["Retry-After"]) > 0
    assert player.get("/api/game").json["game"] == game
    assert player.post(path, json=move).json["game"]["revision"] == 1


class TimedResponse(Future):
    def result(self, timeout=5):
        return super().result(timeout=timeout)


class ControlledPool:
    """Hold the worker responses so tests can control the ordering without sleeps."""

    def __init__(self, submitted):
        self.submitted = submitted

    def submit(self, function, *args):
        future = TimedResponse()
        if args:
            self.submitted.put(future)
        else:
            future.set_result({})
        return future

    def shutdown(self, **_kwargs):
        pass


def test_queue_bounds_work_and_recovers_after_worker_exit(monkeypatch):
    submitted = Queue()
    monkeypatch.setattr(TurnQueue, "_new_pool", lambda _: ControlledPool(submitted))
    turns = TurnQueue(None, None)
    with ThreadPoolExecutor(max_workers=3) as clients:
        calls = []
        responses = []
        try:
            for player in ("A", "B", "C"):
                calls.append(clients.submit(turns.run, "start", player))
                responses.append(submitted.get(timeout=2))
                if player == "A":
                    with pytest.raises(Busy):
                        turns.run("start", "A")
            with pytest.raises(Busy):
                turns.run("start", "D")
        finally:
            for response in responses:
                response.set_exception(BrokenProcessPool())
        for call in calls:
            with pytest.raises(Busy):
                call.result(timeout=2)
        retried = clients.submit(turns.run, "start", "A")
        submitted.get(timeout=2).set_result((200, {"revision": 0}))
        assert retried.result(timeout=2) == {"revision": 0}
    turns.close()
