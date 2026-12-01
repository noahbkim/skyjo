"""Lossless adapter between the reference two-player state and compact storage."""

import numpy as np

from skyjo.engine import game as sj


def pack(state):
    if state.players != 2:
        raise ValueError("The prototype supports two players")
    table = state.table[:2]
    if (
        table.shape != (2, 3, 4, 17)
        or not np.isin(table, (0, 1)).all()
        or not (table.sum(axis=-1) == 1).all()
    ):
        raise ValueError("Native state requires one-hot cards with shape (2, 3, 4, 17)")
    packed = np.concatenate(
        (
            state.game,
            table.argmax(-1).ravel(),
            state.deck,
            [
                state.turn,
                -1 if state.countdown is None else state.countdown,
                -1 if state.pending_card is None else state.pending_card,
            ],
        )
    )
    if (
        packed.shape != (92,)
        or not np.isfinite(packed).all()
        or not (packed == np.floor(packed)).all()
    ):
        raise ValueError("Native state requires 92 integer fields")
    if (packed < -32768).any() or (packed > 32767).any():
        raise ValueError("Native state fields exceed int16 storage")
    return packed.astype(np.int16)


def unpack(data):
    from .backend import native

    # Diagnostic adapter only: native search itself never packs/unpacks per leaf.
    native.inspect(data)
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
