"""Lossless adapter between the reference two-player state and compact storage."""

import numpy as np
from skyjo.engine import game as sj


def pack(state):
    if state.players != 2:
        raise ValueError("The prototype supports two players")
    return np.concatenate(
        (
            state.game,
            state.table[:2].argmax(-1).ravel(),
            state.deck,
            [
                state.turn,
                -1 if state.countdown is None else state.countdown,
                -1 if state.pending_card is None else state.pending_card,
            ],
        )
    ).astype(np.int16)


def unpack(data):
    table = np.zeros((8, 3, 4, 17), np.int16)
    table[:2] = np.eye(17, dtype=np.int16)[data[50:74].reshape(2, 3, 4)]
    return sj.Skyjo(
        data[:50].copy(),
        table,
        data[74:89].copy(),
        2,
        int(data[89]),
        None if data[91] < 0 else int(data[91]),
        None if data[90] < 0 else int(data[90]),
    )
