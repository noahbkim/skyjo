"""Portable, public JSON lines. Only active players' card indices are stored."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from skyjo.engine import game
from skyjo.experiments.replay_pool import reserved_deals
from skyjo.simulation.recording import state_from_dict

DATASET = Path(__file__).resolve().parents[2] / "data/validation/scenarios-v1"
VERSION = "skyjo-scenarios-v1"
SHA256 = "947fa0500794ad73f4adf9e8352c8f8974965e6e2c268015dfac70c85581feca"


def encode(state):
    if state.players != 2 or state.pending_card is not None or np.any(state.deck < 0):
        raise ValueError("Expected public two-player state")
    game.validate(state)
    return {
        "game": state.game.tolist(),
        "cards": game.get_table(state).argmax(-1).tolist(),
        "deck": state.deck.tolist(),
        "turn": state.turn,
        "countdown": state.countdown,
    }


def decode(data):
    fields = dict(data)
    cards = np.array(fields.pop("cards"))
    if cards.shape != (2, 3, 4) or np.any((cards < 0) | (cards >= game.FINGER_SIZE)):
        raise ValueError("Invalid card indices")
    table = np.zeros((game.PLAYER_COUNT, 3, 4, game.FINGER_SIZE), dtype=np.int16)
    table[:2] = np.eye(game.FINGER_SIZE, dtype=np.int16)[cards]
    state = state_from_dict(dict(fields, table=table, players=2, pending_card=None), 2)
    if np.any(state.deck < 0):
        raise ValueError("Negative unseen count")
    return state


def load(directory=DATASET):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    raw = gzip.decompress((directory / "positions.jsonl.gz").read_bytes())
    if (
        manifest["format"] != VERSION
        or hashlib.sha256(raw).hexdigest() != SHA256
        or manifest["sha256"] != SHA256
    ):
        raise ValueError("Scenario panel checksum or version mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != manifest["positions"] or len({c["id"] for c in rows}) != len(rows):
        raise ValueError("Incomplete panel or duplicate position ID")
    reserved = set(manifest["reserved_deal_seeds"])
    if (
        len(reserved) != 2816
        or not {c["deal_seed"] for c in rows} <= reserved <= reserved_deals()
    ):
        raise ValueError("Missing validation deal reservation")
    return manifest, rows
