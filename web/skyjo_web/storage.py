"""SQLite storage for identified friends, match history, and moderation."""

import hashlib
import json
import secrets
import sqlite3
import time
import unicodedata
from contextlib import closing, contextmanager
from pathlib import Path

from . import undo
from .progress import add_stored_progress

PLAYER_SESSION_SECONDS = 365 * 86400


class GameError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


_SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,
    token_hash BLOB NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS player_sessions (
    token_hash BLOB PRIMARY KEY NOT NULL,
    player_id TEXT NOT NULL REFERENCES players(id),
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS player_session_expiry ON player_sessions(expires_at);
CREATE TABLE IF NOT EXISTS games (
    id TEXT PRIMARY KEY,
    player_id TEXT NOT NULL REFERENCES players,
    human_seat INTEGER NOT NULL,
    opponent_id TEXT NOT NULL,
    seed TEXT NOT NULL,
    match_metadata TEXT NOT NULL,
    revision INTEGER NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active','finished','resigned')),
    result TEXT CHECK(result IN ('win','loss','tie')),
    snapshot BLOB NOT NULL,
    view TEXT NOT NULL,
    hidden INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON games(player_id) WHERE status='active';
CREATE INDEX IF NOT EXISTS recent_player_games ON games(player_id, started_at DESC);
CREATE TABLE IF NOT EXISTS moderation_log (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games,
    hidden INTEGER NOT NULL,
    reason TEXT NOT NULL,
    changed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS undo_events (
    game_id TEXT NOT NULL REFERENCES games,
    revision INTEGER NOT NULL,
    undone_revision INTEGER NOT NULL,
    frame_count INTEGER NOT NULL,
    seed TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (game_id,revision),
    UNIQUE (game_id,undone_revision)
);
CREATE TABLE IF NOT EXISTS undo_views (
    game_id TEXT NOT NULL REFERENCES games,
    move_revision INTEGER NOT NULL,
    view TEXT NOT NULL,
    PRIMARY KEY (game_id,move_revision)
);
CREATE TABLE IF NOT EXISTS replay_chunks (
    game_id TEXT NOT NULL REFERENCES games,
    revision INTEGER NOT NULL,
    frames BLOB NOT NULL,
    PRIMARY KEY (game_id, revision)
);
"""


def _hash_token(token):
    return hashlib.sha256(token.encode()).digest()


class Storage:
    def __init__(self, path, opponent_id="CP13"):
        self.path = Path(path)
        self.opponent_id = opponent_id

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db

    def init(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)

    def player(self, token):
        if not isinstance(token, str) or not 1 <= len(token) <= 128:
            return None
        with self.connection() as db:
            row = db.execute(
                """SELECT id,name FROM players WHERE token_hash=?1
                   UNION ALL
                   SELECT p.id,p.name FROM player_sessions s JOIN players p ON p.id=s.player_id
                   WHERE s.token_hash=?1 AND s.expires_at>?2 LIMIT 1""",
                (_hash_token(token), int(time.time())),
            ).fetchone()
        return dict(row) if row else None

    def register(self, name):
        """Join or resume the named player after the caller verifies the group invite."""
        name = (
            unicodedata.normalize("NFKC", name).strip() if isinstance(name, str) else ""
        )
        if not 1 <= len(name) <= 32 or not all(
            c.isalnum() or c in " _-.'’" for c in name
        ):
            raise GameError(
                400, "Use 1–32 letters, numbers, spaces, or name punctuation."
            )
        if not any(c.isalnum() for c in name):
            raise GameError(400, "Include at least one letter or number in your name.")
        token = secrets.token_urlsafe(32)
        player_id = secrets.token_urlsafe(16)
        key, token_hash = name.casefold(), _hash_token(token)
        with self.connection() as db:
            inserted = db.execute(
                """INSERT INTO players(id,name,name_key,token_hash) VALUES(?,?,?,?)
                   ON CONFLICT(name_key) DO NOTHING""",
                (player_id, name, key, token_hash),
            )
            if inserted.rowcount:
                return {"id": player_id, "name": name}, token
            player = db.execute(
                "SELECT id,name FROM players WHERE name_key=?", (key,)
            ).fetchone()
            now = int(time.time())
            db.execute("DELETE FROM player_sessions WHERE expires_at<=?", (now,))
            db.execute(
                "INSERT INTO player_sessions(token_hash,player_id,expires_at) VALUES(?,?,?)",
                (token_hash, player["id"], now + PLAYER_SESSION_SECONDS),
            )
        return dict(player), token

    def _view(self, query, params):
        with self.connection() as db:
            row = db.execute(query, params).fetchone()
            if not row:
                return None
            view = json.loads(row["view"])
            if "can_undo" not in view:
                # Pre-upgrade games already record each request's starting state.
                used = db.execute(
                    "SELECT count(*) FROM undo_events WHERE game_id=?", (view["id"],)
                ).fetchone()[0]
                available = (
                    view["status"] == "active"
                    and undo.last_decision(db, view["id"], row["human_seat"])
                    is not None
                )
                undo.add_availability(view, used, available)
            return add_stored_progress(view, row["snapshot"], row["human_seat"])

    def active(self, player_id):
        return self._view(
            "SELECT view,snapshot,human_seat FROM games WHERE player_id=? AND status='active'",
            (player_id,),
        )

    def latest(self, player_id):
        return self._view(
            "SELECT view,snapshot,human_seat FROM games WHERE player_id=? ORDER BY started_at DESC,rowid DESC LIMIT 1",
            (player_id,),
        )

    def get(self, player_id, game_id):
        view = self._view(
            "SELECT view,snapshot,human_seat FROM games WHERE id=? AND player_id=?",
            (game_id, player_id),
        )
        if view is None:
            raise GameError(404, "Game not found.")
        return view

    def standings(self):
        with self.connection() as db:
            rows = db.execute(
                """SELECT p.name, count(*) AS games,
                          sum(g.result='win') AS wins, sum(g.result='loss') AS losses,
                          sum(g.result='tie') AS ties, sum(g.status='resigned') AS resignations,
                          avg(CASE g.result WHEN 'win' THEN 1.0 WHEN 'tie' THEN 0.5 ELSE 0.0 END) AS win_rate
                   FROM games g JOIN players p ON p.id=g.player_id
                   WHERE g.hidden=0 AND g.result IS NOT NULL
                   GROUP BY p.id ORDER BY win_rate DESC,games DESC,p.name_key"""
            ).fetchall()
        return [dict(row) for row in rows]

    def games(self, limit=None, offset=0):
        with self.connection() as db:
            rows = db.execute(
                """SELECT g.id,p.name,g.human_seat,g.opponent_id,g.status,g.result,g.hidden,g.reason,
                          g.started_at,g.updated_at,g.match_metadata,g.view,
                          (SELECT count(*) FROM undo_events u WHERE u.game_id=g.id) AS undos_used
                   FROM games g JOIN players p ON p.id=g.player_id
                   ORDER BY g.started_at DESC,g.rowid DESC LIMIT ? OFFSET ?""",
                (-1 if limit is None else limit, offset),
            ).fetchall()
        summaries = []
        for row in rows:
            summary = dict(row)
            view = json.loads(summary.pop("view"))
            summary.update({k: view[k] for k in ("round", "scores", "round_scores")})
            summary["hidden"] = bool(summary["hidden"])
            summary["match_metadata"] = json.loads(summary["match_metadata"])
            summaries.append(summary)
        return summaries

    def moderate(self, game_id, hidden, reason=""):
        if type(hidden) is not bool or not isinstance(reason, str) or len(reason) > 200:
            raise GameError(
                400, "Use a visibility flag and a reason of up to 200 characters."
            )
        reason = reason.strip()
        if hidden and not reason:
            raise GameError(400, "Give a reason for excluding this result.")
        with self.connection() as db:
            row = db.execute(
                "SELECT status FROM games WHERE id=?", (game_id,)
            ).fetchone()
            if not row:
                raise GameError(404, "Game not found.")
            if row["status"] == "active":
                raise GameError(409, "The game is still in progress.")
            db.execute(
                "UPDATE games SET hidden=?,reason=? WHERE id=?",
                (hidden, reason, game_id),
            )
            db.execute(
                """INSERT INTO moderation_log(game_id,hidden,reason,changed_at)
                   VALUES(?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))""",
                (game_id, hidden, reason),
            )
