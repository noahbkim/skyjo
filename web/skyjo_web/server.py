"""HTTP interface for the hosted table. Run a single instance per database."""

import hashlib
import hmac
import logging
import os
from collections import OrderedDict
from functools import wraps
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

from flask import Flask, g, jsonify, request
from itsdangerous import BadData, URLSafeTimedSerializer
from werkzeug.exceptions import HTTPException

from skyjo.engine import game as sj

from .game_service import GameError, Store
from .native_runtime import OPPONENT_ID
from .storage import PLAYER_SESSION_SECONDS
from .turns import Busy, TurnQueue


class Attempts:
    """Fixed-window limits for enrollment, owner authentication and new games."""

    def __init__(self):
        self.windows = OrderedDict()
        self.lock = Lock()

    def check(self, key, maximum, seconds):
        now = monotonic()
        with self.lock:
            end, count = self.windows.get(key, (0, 0))
            if now >= end:
                end, count = now + seconds, 0
            if count >= maximum:
                raise GameError(429, "Too many attempts. Please try again later.")
            self.windows[key] = (end, count + 1)
            self.windows.move_to_end(key)
            if len(self.windows) > 4096:
                self.windows.popitem(last=False)


def _matches(candidate, secret):
    return (
        isinstance(candidate, str)
        and candidate.isascii()
        and hmac.compare_digest(candidate.encode(), secret.encode())
    )


def create_app(store, turns, *, origin, invite, owner, behind_apache=False):
    if min(len(invite), len(owner)) < 24 or invite == owner:
        raise ValueError(
            "Use distinct random invitation and owner secrets of at least 24 characters."
        )
    parsed = urlsplit(origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.path:
        raise ValueError(
            "Set SKYJO_ORIGIN to the public origin without a trailing slash."
        )
    app = Flask(__name__, static_folder="static")
    app.config.update(MAX_CONTENT_LENGTH=4096, TRUSTED_HOSTS=[parsed.hostname])
    secure = parsed.scheme == "https"
    prefix = "__Host-" if secure else ""
    player_cookie = prefix + "skyjo_player"
    admin_cookie = prefix + "skyjo_owner"
    signer = URLSafeTimedSerializer(owner, salt="skyjo-owner-session-v1")
    attempts = Attempts()
    assets = sorted(Path(app.static_folder).glob("app.*"))
    version = hashlib.sha256(
        b"".join(path.read_bytes() for path in assets)
    ).hexdigest()[:14]
    html = (Path(app.static_folder) / "index.html").read_text()
    for path in assets:
        html = html.replace(
            f'/static/{path.name}"', f'/static/{path.name}?v={version}"'
        )

    def set_cookie(response, name, value, age):
        response.set_cookie(
            name,
            value,
            max_age=age,
            secure=secure,
            httponly=True,
            samesite="Strict",
            path="/",
        )
        return response

    def client_address():
        if behind_apache and request.remote_addr in ("127.0.0.1", "::1"):
            return request.headers.get("X-Skyjo-Client", request.remote_addr)
        return request.remote_addr

    @app.before_request
    def authorize_request():
        if request.method == "POST":
            if not request.is_json:
                raise GameError(415, "Use a JSON request.")
            if (
                request.headers.get("Origin", origin) != origin
                or request.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                raise GameError(403, "Open the game in its own tab to continue.")
            body = request.get_json()
            if not isinstance(body, dict):
                raise GameError(400, "Expected a JSON object.")
            g.body = body
        if request.path.startswith("/api/"):
            g.player = store.player(request.cookies.get(player_cookie))
            try:
                g.admin = (
                    signer.loads(
                        request.cookies.get(admin_cookie, ""), max_age=8 * 3600
                    )
                    == "owner"
                )
            except BadData:
                g.admin = False

    @app.after_request
    def headers(response):
        cacheable = (
            request.endpoint == "static"
            and request.args.get("v") == version
            and response.status_code == 200
        )
        response.headers["Cache-Control"] = (
            "public, max-age=31536000, immutable" if cacheable else "private, no-store"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; base-uri 'none'; object-src 'none'; frame-ancestors 'none'; form-action 'self'; img-src 'self' data:"
        )
        if secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000"
        return response

    @app.errorhandler(GameError)
    def game_error(exc):
        response = jsonify(error=str(exc))
        response.status_code = exc.status
        if isinstance(exc, Busy):
            response.headers["Retry-After"] = "2"
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc):
        return jsonify(error=exc.name), exc.code

    def player_required(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not g.player:
                raise GameError(401, "Join with the group invitation to play.")
            return fn(*args, **kwargs)

        return wrapped

    def owner_required(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not g.admin:
                raise GameError(403, "Owner access is required.")
            return fn(*args, **kwargs)

        return wrapped

    @app.get("/")
    @app.get("/standings")
    @app.get("/admin")
    def screen():
        return html

    @app.get("/api/me")
    def me():
        return jsonify(player=g.player, admin=g.admin)

    @app.post("/api/join")
    def join():
        if g.player:
            return jsonify(player=g.player)
        key = client_address()
        attempts.check(("join", key), 25, 600)
        if not _matches(g.body.get("invite"), invite):
            raise GameError(403, "Open the private group invitation to join.")
        player, token = store.register(g.body.get("name"))
        return set_cookie(
            jsonify(player=player), player_cookie, token, PLAYER_SESSION_SECONDS
        )

    @app.get("/api/game")
    @player_required
    def current():
        return jsonify(game=store.latest(g.player["id"]))

    @app.post("/api/game")
    @player_required
    def start():
        player = g.player["id"]
        existing = store.active(player)
        if existing:
            return jsonify(game=existing)
        attempts.check(("start", player), 20, 600)
        return jsonify(game=turns.run("start", player))

    @app.post("/api/game/<game_id>/move")
    @player_required
    def move(game_id):
        player = g.player["id"]
        revision, action = g.body.get("revision"), g.body.get("action")
        game = store.get(player, game_id)
        if (
            type(revision) is not int
            or revision != game["revision"]
            or game["status"] != "active"
        ):
            raise GameError(409, "This table has changed. Reload its current position.")
        if not (action == "next_round" and game["phase"] == "round_end") and not (
            type(action) is int and action in game["legal_actions"]
        ):
            raise GameError(400, "Choose a legal move.")
        if action in (sj.MASK_DRAW, sj.MASK_TAKE):
            return jsonify(
                game=store.human_move(
                    player, game_id, revision, action, turns.match_metadata
                )
            )
        return jsonify(game=turns.run("move", player, game_id, revision, action))

    @app.post("/api/game/<game_id>/undo")
    @player_required
    def undo(game_id):
        return jsonify(game=store.undo(g.player["id"], game_id, g.body.get("revision")))

    @app.post("/api/game/<game_id>/resign")
    @player_required
    def resign(game_id):
        return jsonify(
            game=store.resign(g.player["id"], game_id, g.body.get("revision"))
        )

    @app.get("/api/standings")
    def standings():
        if not (g.player or g.admin):
            raise GameError(401, "Join with the group invitation to view standings.")
        return jsonify(standings=store.standings())

    @app.post("/api/admin/login")
    def login():
        key = client_address()
        attempts.check(("admin", key), 8, 600)
        if not _matches(g.body.get("secret"), owner):
            raise GameError(403, "Owner access was not recognized.")
        return set_cookie(
            jsonify(admin=True), admin_cookie, signer.dumps("owner"), 8 * 3600
        )

    @app.post("/api/admin/logout")
    def logout():
        return set_cookie(jsonify(admin=False), admin_cookie, "", 0)

    @app.get("/api/admin/games")
    @owner_required
    def games():
        return jsonify(games=store.games())

    @app.post("/api/admin/games/<game_id>/moderate")
    @owner_required
    def moderate(game_id):
        store.moderate(game_id, g.body.get("hidden"), g.body.get("reason", ""))
        return jsonify(ok=True)

    @app.get("/api/admin/games/<game_id>/replay")
    @owner_required
    def replay(game_id):
        response = jsonify(store.export(game_id))
        response.headers.set(
            "Content-Disposition", "attachment", filename=f"skyjo-{game_id}.json"
        )
        return response

    @app.get("/api/admin/export")
    @owner_required
    def export():
        response = jsonify(
            games=[
                r for r in store.games() if not r["hidden"] and r["result"] is not None
            ]
        )
        response.headers.set(
            "Content-Disposition", "attachment", filename="skyjo-results.json"
        )
        return response

    return app


def main():
    from waitress import serve

    logging.basicConfig(level=logging.INFO)
    path = os.environ.get("SKYJO_DB", "/data/game.sqlite3")
    store = Store(path, OPPONENT_ID)
    store.init()
    artifact = Path(__file__).resolve().parents[1] / "model" / "cp13.npz"
    turns = TurnQueue(path, artifact)
    try:
        app = create_app(
            store,
            turns,
            origin=os.environ["SKYJO_ORIGIN"],
            invite=os.environ["SKYJO_INVITE"],
            owner=os.environ["SKYJO_OWNER"],
            behind_apache=os.environ.get("SKYJO_BEHIND_APACHE") == "1",
        )
        # Attach to the WAL without holding a read transaction. Closing the last
        # connection would otherwise checkpoint and remove it between requests.
        with store.connection() as db:
            db.execute("PRAGMA journal_mode").fetchone()
            serve(
                app,
                host=os.environ.get("SKYJO_BIND", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8080")),
                threads=10,
                connection_limit=72,
                max_request_body_size=4096,
                channel_timeout=45,
                clear_untrusted_proxy_headers=True,
            )
    finally:
        turns.close()


if __name__ == "__main__":
    main()
