"""Authoritative, restartable two-player matches over the shared Skyjo session."""

import hashlib
import json
import secrets
import sqlite3
import zlib
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np

from skyjo.engine import game as sj
from skyjo.simulation import recording
from skyjo.simulation.jobs import GameRandomStreams
from skyjo.simulation.session import GameSession

from . import undo
from .playback import card_value, play_ai_turn, table_picture
from .progress import add_stored_progress, round_progress
from .storage import GameError, Storage


def _now():
    return datetime.now(UTC).isoformat()


def _pack(value):
    return zlib.compress(
        json.dumps(value, separators=(",", ":"), allow_nan=False).encode(), level=1
    )


def _unpack(value):
    return json.loads(zlib.decompress(value))


@cache
def _rules_hash():
    return hashlib.sha256(Path(sj.__file__).read_bytes()).hexdigest()


def _match_metadata(opponent):
    return {"rules_sha256": _rules_hash(), **getattr(opponent, "match_metadata", {})}


def _metadata(name, human_seat, opponent_id):
    seats = [{"name": opponent_id, "kind": "search", "opponent_id": opponent_id}] * 2
    seats[human_seat] = {"name": name, "kind": "human"}
    return seats


def _session(seed, human_seat, name, opponent_id, opponent):
    bot_rng = GameRandomStreams.from_seed(seed).search
    players = [None, None]
    players[1 - human_seat] = opponent(bot_rng)
    return GameSession(
        players, seed=seed, metadata=_metadata(name, human_seat, opponent_id)
    ), bot_rng


def _snapshot(session, bot_rng):
    frames = recording.to_dict(session.recording)["frames"]
    last = frames.pop()
    return _pack(
        {
            "version": 1,
            "last": last,
            "environment": session.streams.environment.bit_generator.state,
            "actions": session.streams.actions.bit_generator.state,
            "bot": bot_rng.bit_generator.state,
        }
    ), _pack(frames)


def _restore(row, opponent):
    snapshot = _unpack(row["snapshot"])
    if snapshot["version"] != 1:
        raise RuntimeError("Unsupported saved game version")
    session, bot_rng = _session(
        int(row["seed"]), row["human_seat"], row["name"], row["opponent_id"], opponent
    )
    last = snapshot["last"]
    state = recording.state_from_dict(last["state"], 2)
    session.recording.frames = [recording.make_frame(state, last["round_number"])]
    session.streams.environment.bit_generator.state = snapshot["environment"]
    session.streams.actions.bit_generator.state = snapshot["actions"]
    bot_rng.bit_generator.state = snapshot["bot"]
    return session, bot_rng


def _view(frame, game_id, revision, human_seat, opponent_id, new_turn, previous=None):
    state = frame.state
    seats = (human_seat, 1 - human_seat)
    previous = previous or {}
    picture = table_picture(
        state, human_seat, previous.get("discard_card", previous.get("top_card"))
    )
    scores = sj.get_fixed_perspective_game_scores(state)
    phase = frame.event
    if phase == "decision":
        phase = ("opening", "draw", "drawn", "taken")[sj.get_action(state)]
    result = None
    if frame.winners is not None:
        result = (
            "tie"
            if len(frame.winners) == 2
            else "win"
            if human_seat in frame.winners
            else "loss"
        )
    ai_moves = []
    if new_turn:
        ai_moves = [step["text"] for step in new_turn["steps"]]
    elif previous.get("last_ai_turn") is None:
        # Older rows have a text recap but no public playback pictures yet.
        ai_moves = previous.get("ai_moves", [])
    return {
        "id": game_id,
        "revision": revision,
        "status": "finished" if frame.event == "game_end" else "active",
        "round": frame.round_number,
        "phase": phase,
        "progress": round_progress(state, human_seat),
        **picture,
        "scores": [int(scores[i]) for i in seats],
        "top_card": card_value(sj.get_top(state)),
        "legal_actions": list(map(int, np.flatnonzero(sj.actions(state))))
        if frame.event == "decision" and sj.get_player(state) == human_seat
        else [],
        "round_scores": [int(frame.round_scores[i]) for i in seats]
        if frame.round_scores is not None
        else None,
        "result": result,
        "opponent_id": opponent_id,
        "ai_moves": ai_moves,
        "last_ai_turn": new_turn or previous.get("last_ai_turn"),
    }


class _HumanOnlyOpponent:
    """Preserve the pinned match identity for a transition with no search."""

    def __init__(self, match_metadata):
        self.match_metadata = match_metadata

    def __call__(self, rng):
        return self

    def get_action_probabilities(self, state):
        raise RuntimeError("Unexpected AI turn during a human-only transition")


class Store(Storage):
    def human_move(self, player_id, game_id, revision, action, match_metadata):
        """Draw or take on the HTTP thread using the shared durable transition."""
        if type(action) is not int or action not in (sj.MASK_DRAW, sj.MASK_TAKE):
            raise GameError(400, "This action requires the game worker.")
        return self.move(
            player_id, game_id, revision, action, _HumanOnlyOpponent(match_metadata)
        )

    def start(self, player_id, opponent):
        existing = self.active(player_id)
        if existing:
            return existing
        with self.connection() as db:
            row = db.execute(
                "SELECT name FROM players WHERE id=?", (player_id,)
            ).fetchone()
        if not row:
            raise GameError(404, "Player not found.")
        game_id = secrets.token_urlsafe(16)
        seed, seat = secrets.randbits(128), secrets.randbelow(2)
        session, bot_rng = _session(seed, seat, row["name"], self.opponent_id, opponent)
        moves = play_ai_turn(session, seat, 0)
        view = _view(
            session.recording.frames[-1], game_id, 0, seat, self.opponent_id, moves
        )
        undo.add_availability(view, 0, False)
        snapshot, frames = _snapshot(session, bot_rng)
        created_at = _now()
        try:
            with self.connection() as db:
                db.execute(
                    """INSERT INTO games(id,player_id,human_seat,opponent_id,seed,match_metadata,revision,status,snapshot,view,started_at,updated_at)
                       VALUES(?,?,?,?,?,?,0,'active',?,?,?,?)""",
                    (
                        game_id,
                        player_id,
                        seat,
                        self.opponent_id,
                        str(seed),
                        json.dumps(_match_metadata(opponent)),
                        snapshot,
                        json.dumps(view),
                        created_at,
                        created_at,
                    ),
                )
                db.execute(
                    "INSERT INTO replay_chunks VALUES (?,?,?)", (game_id, 0, frames)
                )
        except sqlite3.IntegrityError:
            existing = self.active(player_id)
            if existing:
                return existing
            raise
        return view

    @staticmethod
    def _current(db, player_id, game_id, revision):
        if type(revision) is not int or revision < 0:
            raise GameError(400, "Supply the game revision.")
        row = db.execute(
            """SELECT g.*,p.name,(SELECT count(*) FROM undo_events u WHERE u.game_id=g.id) AS undos_used
               FROM games g JOIN players p ON p.id=g.player_id WHERE g.id=? AND g.player_id=?""",
            (game_id, player_id),
        ).fetchone()
        if not row:
            raise GameError(404, "Game not found.")
        if row["revision"] != revision or row["status"] != "active":
            raise GameError(
                409, "The game has changed. Refresh to see the current table."
            )
        return row

    def move(self, player_id, game_id, revision, action, opponent):
        with self.connection() as db:
            row = self._current(db, player_id, game_id, revision)
        if row["opponent_id"] != self.opponent_id or json.loads(
            row["match_metadata"]
        ) != _match_metadata(opponent):
            raise GameError(
                409, "This game requires its original rules and opponent version."
            )
        view = json.loads(row["view"])
        if action == "next_round":
            if view["phase"] != "round_end":
                raise GameError(400, "This round is still in play.")
        elif type(action) is not int or action not in view["legal_actions"]:
            raise GameError(400, "Choose a legal move.")
        session, bot_rng = _restore(row, opponent)
        if action == "next_round":
            session.advance()
        else:
            session.advance(action=action)
        new_turn = play_ai_turn(session, row["human_seat"], revision + 1)
        view = _view(
            session.recording.frames[-1],
            game_id,
            revision + 1,
            row["human_seat"],
            self.opponent_id,
            new_turn,
            view,
        )
        undo.add_availability(view, row["undos_used"], action != "next_round")
        snapshot, frames = _snapshot(session, bot_rng)
        with self.connection() as db:
            changed = db.execute(
                """UPDATE games SET revision=revision+1,status=?,result=?,snapshot=?,view=?,updated_at=?
                   WHERE id=? AND revision=? AND status='active'""",
                (
                    view["status"],
                    view["result"],
                    snapshot,
                    json.dumps(view),
                    _now(),
                    game_id,
                    revision,
                ),
            )
            if changed.rowcount != 1:
                raise GameError(409, "The game advanced in another request.")
            db.execute(
                "INSERT INTO replay_chunks VALUES(?,?,?)",
                (game_id, revision + 1, frames),
            )
            if view["can_undo"]:
                db.execute(
                    "INSERT INTO undo_views(game_id,move_revision,view) VALUES(?,?,?)",
                    (game_id, revision + 1, row["view"]),
                )
            # The remaining allowance bounds how many prior displays can be revisited.
            keep = view["undos_remaining"] if view["can_undo"] else 0
            db.execute(
                """DELETE FROM undo_views WHERE game_id=? AND move_revision NOT IN
                   (SELECT move_revision FROM undo_views WHERE game_id=? ORDER BY move_revision DESC LIMIT ?)""",
                (game_id, game_id, keep),
            )
        return view

    def undo(self, player_id, game_id, revision):
        with self.connection() as db:
            # Serialize this short, model-free restore with move/resign commits.
            db.execute("BEGIN IMMEDIATE")
            row = self._current(db, player_id, game_id, revision)
            used = row["undos_used"]
            if used >= undo.LIMIT:
                raise GameError(409, "Both undos have been used.")
            point = undo.last_decision(db, game_id, row["human_seat"])
            if point is None:
                raise GameError(409, "There is no human move to undo in this round.")
            cut, removed_frames = point
            first = removed_frames[0]
            state = recording.state_from_dict(first["state"], 2)
            frame = recording.make_frame(state, first["round_number"])
            last = dict(
                first,
                action=None,
                probabilities=None,
                training_policy=None,
                diagnostics=[],
            )
            seed = secrets.randbits(128)
            streams = GameRandomStreams.from_seed(seed)
            snapshot = _pack(
                {
                    "version": 1,
                    "last": last,
                    "environment": streams.environment.bit_generator.state,
                    "actions": streams.actions.bit_generator.state,
                    "bot": streams.search.bit_generator.state,
                }
            )
            now = _now()
            db.execute(
                """INSERT INTO undo_events(game_id,revision,undone_revision,seed,created_at,frame_count)
                   VALUES (?,?,?,?,?,?)""",
                (game_id, revision + 1, cut, str(seed), now, len(removed_frames)),
            )
            db.execute(
                "DELETE FROM replay_chunks WHERE game_id=? AND revision=?",
                (game_id, cut),
            )
            saved = db.execute(
                "SELECT view FROM undo_views WHERE game_id=? AND move_revision=?",
                (game_id, cut),
            ).fetchone()
            if saved:
                view = add_stored_progress(
                    json.loads(saved["view"]), snapshot, row["human_seat"]
                )
                view["revision"] = revision + 1
            else:
                # Earlier releases did not cache historical public views. The
                # retained engine frames still recover every card that was public.
                prior = {}
                turn = json.loads(row["view"]).get("last_ai_turn")
                if turn and turn["revision"] < cut:
                    prior["last_ai_turn"] = turn
                if sj.get_action(state) == sj.ACTION_FLIP_OR_REPLACE:
                    _, prefix = undo.latest_chunk(db, game_id)
                    if prefix and prefix[-1]["action"] == sj.MASK_DRAW:
                        before_draw = recording.state_from_dict(prefix[-1]["state"], 2)
                        prior["discard_card"] = card_value(sj.get_top(before_draw))
                view = _view(
                    frame,
                    game_id,
                    revision + 1,
                    row["human_seat"],
                    row["opponent_id"],
                    None,
                    prior,
                )
            available = (
                used + 1 < undo.LIMIT
                and undo.last_decision(db, game_id, row["human_seat"]) is not None
            )
            undo.add_availability(view, used + 1, available)
            changed = db.execute(
                """UPDATE games SET revision=revision+1,snapshot=?,view=?,updated_at=?
                   WHERE id=? AND revision=? AND status='active'""",
                (snapshot, json.dumps(view), now, game_id, revision),
            )
            if changed.rowcount != 1:
                raise GameError(409, "The game advanced in another request.")
            db.execute(
                "DELETE FROM undo_views WHERE game_id=? AND (move_revision=? OR ?=0)",
                (game_id, cut, view["undos_remaining"]),
            )
        return view

    def resign(self, player_id, game_id, revision):
        with self.connection() as db:
            row = self._current(db, player_id, game_id, revision)
        view = add_stored_progress(
            json.loads(row["view"]), row["snapshot"], row["human_seat"]
        )
        view.update(
            status="resigned", result="loss", legal_actions=[], revision=revision + 1
        )
        undo.add_availability(view, row["undos_used"], False)
        with self.connection() as db:
            changed = db.execute(
                """UPDATE games SET revision=revision+1,status='resigned',result='loss',view=?,updated_at=?
                   WHERE id=? AND revision=? AND status='active'""",
                (json.dumps(view), _now(), game_id, revision),
            )
            if changed.rowcount != 1:
                raise GameError(409, "The game advanced in another request.")
            db.execute("DELETE FROM undo_views WHERE game_id=?", (game_id,))
        return view

    def export(self, game_id):
        """Private operator-only game recording, consistent even during a live move."""
        with self.connection() as db:
            db.execute("BEGIN")
            game = db.execute(
                "SELECT g.*,p.name FROM games g JOIN players p ON p.id=g.player_id WHERE g.id=?",
                (game_id,),
            ).fetchone()
            if not game:
                raise GameError(404, "Game not found.")
            frames, undo_events = undo.export_replay(db, game_id)
            frames.append(_unpack(game["snapshot"])["last"])
            moderation = [
                dict(row)
                for row in db.execute(
                    "SELECT hidden,reason,changed_at FROM moderation_log WHERE game_id=? ORDER BY id",
                    (game_id,),
                )
            ]
        return {
            "format": recording.FORMAT,
            "version": recording.VERSION,
            "players": _metadata(game["name"], game["human_seat"], game["opponent_id"]),
            "seed": int(game["seed"]),
            "created_at": game["started_at"],
            "complete": game["status"] == "finished",
            "frames": frames,
            "match_metadata": json.loads(game["match_metadata"]),
            "moderation": moderation,
            "undo_events": undo_events,
            "web": {
                "undos_used": len(undo_events),
                **{
                    k: game[k]
                    for k in (
                        "id",
                        "human_seat",
                        "opponent_id",
                        "status",
                        "result",
                        "hidden",
                        "reason",
                        "updated_at",
                    )
                },
            },
        }
