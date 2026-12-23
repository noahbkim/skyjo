"""Find the last human decision on the retained branch and export its rerolls."""

import json
import zlib

LIMIT = 2


def latest_chunk(db, game_id):
    row = db.execute(
        "SELECT revision,frames FROM replay_chunks WHERE game_id=? ORDER BY revision DESC LIMIT 1",
        (game_id,),
    ).fetchone()
    if row is None:
        return None
    return row["revision"], json.loads(zlib.decompress(row["frames"]))


def last_decision(db, game_id, human_seat):
    chunk = latest_chunk(db, game_id)
    if not chunk:
        return None
    revision, frames = chunk
    if not revision or not frames:
        return None
    first = frames[0]
    # A next-round command starts with the previous round's score frame. The
    # initial chunk can also contain an AI opener. Neither is a human decision.
    if first["event"] != "decision" or first["state"]["turn"] % 2 != human_seat:
        return None
    return revision, frames


def add_availability(view, used, available):
    remaining = LIMIT - used
    view.update(
        undos_remaining=remaining,
        can_undo=bool(remaining and available and view["status"] == "active"),
    )
    return view


def export_replay(db, game_id):
    events = []
    sizes = {}
    for row in db.execute(
        "SELECT revision,undone_revision,seed,created_at,frame_count FROM undo_events WHERE game_id=? ORDER BY revision",
        (game_id,),
    ):
        event = {**dict(row), "seed": int(row["seed"]), "applies_to_replay": True}
        sizes[event["undone_revision"]] = event.pop("frame_count")
        events.append(event)
    frames = []
    for revision, blob in db.execute(
        "SELECT revision,frames FROM replay_chunks WHERE game_id=? ORDER BY revision",
        (game_id,),
    ):
        chunk = json.loads(zlib.decompress(blob))
        sizes[revision] = len(chunk)
        frames.extend(chunk)
    # Record the position at the moment of each rewind; a second rewind can
    # cross the first one and replace its seed before it affects retained play.
    discarded = set()
    for index, event in enumerate(events):
        cut = event["undone_revision"]
        event["frame_index"] = sum(
            size for r, size in sizes.items() if r < cut and r not in discarded
        )
        for earlier in events[:index]:
            if earlier["frame_index"] >= event["frame_index"]:
                earlier["applies_to_replay"] = False
        discarded.add(cut)
    return frames, events
