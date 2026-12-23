"""Stable game identities and independent streams, unaffected by worker scheduling."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .play import GameResult


def derive_game_seed(run_seed: int, game_index: int, stream: int = 0) -> int:
    if min(run_seed, game_index, stream) < 0:
        raise ValueError("Seed, game index, and stream must be nonnegative")
    return int(
        np.random.SeedSequence([run_seed, game_index, stream]).generate_state(1)[0]
    )


SEAT_ORDERS = (("control", "variant"), ("variant", "control"))


class GameJob(NamedTuple):
    index: int
    seed: int
    seats: tuple[str, str]


def paired_jobs(seed: int, seed_count: int) -> list[GameJob]:
    """Replay each deal with swapped seats, always scheduling control first."""
    jobs = []
    for index in range(seed_count):
        deal = derive_game_seed(seed, index, 0x4556414C)
        jobs.extend(GameJob(index, deal, seats) for seats in SEAT_ORDERS)
    return jobs


def game_id(index: int, seats) -> int:
    """Stable report and replay order, independent of worker completion."""
    return 2 * index + SEAT_ORDERS.index(tuple(seats))


def record_order(record: dict) -> int:
    return game_id(record["seed_index"], record["seats"])


@dataclass(frozen=True)
class GeneratedGame:
    global_game_index: int
    play_seed: int
    result: GameResult


@dataclass(frozen=True)
class GameRandomStreams:
    environment: np.random.Generator
    actions: np.random.Generator
    search: np.random.Generator

    @classmethod
    def from_seed(cls, seed: int):
        return cls(
            *(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
        )
