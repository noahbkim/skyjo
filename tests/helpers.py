"""Small deterministic helpers for gameplay tests."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from skyjo.engine import game as sj


def result_digest(result, rng_state):
    digest = hashlib.sha256(json.dumps(rng_state, sort_keys=True).encode())
    for field in dataclasses.fields(result.summary):
        value = getattr(result.summary, field.name)
        if isinstance(value, np.ndarray):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
        else:
            digest.update(repr(value).encode())
    digest.update(result.action_probabilities.tobytes())
    digest.update(result.training_policy.tobytes())
    digest.update(
        repr([r.effective_merge_symmetric_actions for r in result.roots]).encode()
    )
    return digest.hexdigest()


class NaiveQuickFinishPlayer:
    """A player that plays an action to finish the game as quickly as possible."""

    def get_action_probabilities(
        self, game_state: sj.Skyjo
    ) -> np.ndarray[tuple[int], np.float32]:
        probabilities = np.zeros(sj.MASK_SIZE, dtype=np.float32)
        probabilities[sj.quick_finish_action(game_state)] = 1
        return probabilities


@dataclasses.dataclass(frozen=True)
class FrozenCase:
    name: str
    cohort: str
    state: sj.Skyjo
    metadata: dict


def load_cases(
    path: Path = Path(__file__).resolve().parents[1]
    / "configs/benchmarks/search_positions.json",
) -> tuple[dict, list[FrozenCase]]:
    """Load compact public states; every included state is validated by the engine."""
    payload = json.loads(path.read_text())
    if (
        payload["format"] != "skyjo.search-benchmark-fixtures"
        or payload["version"] != 1
    ):
        raise ValueError("Unsupported search benchmark fixture format")
    cases = []
    for raw in payload["cases"]:
        data = dict(raw["state"])
        cards = np.asarray(data.pop("cards"), dtype=int)
        if cards.shape != (data["players"], sj.ROW_COUNT, sj.COLUMN_COUNT):
            raise ValueError("Fixture card layout differs from player count")
        table = np.zeros(
            (sj.PLAYER_COUNT, sj.ROW_COUNT, sj.COLUMN_COUNT, sj.FINGER_SIZE),
            dtype=np.int16,
        )
        table[: data["players"]] = np.eye(sj.FINGER_SIZE, dtype=np.int16)[cards]
        state = sj.Skyjo(
            table=table,
            **{
                k: np.array(v, dtype=np.int16) if k in {"game", "deck"} else v
                for k, v in data.items()
            },
        )
        sj.validate(state)
        cases.append(
            FrozenCase(
                raw["name"],
                raw["cohort"],
                state,
                {k: v for k, v in raw.items() if k != "state"},
            )
        )
    return payload["source"], cases


def search_states():
    """Tactical, terminal and continuing positions for search parity checks."""
    _, cases = load_cases()
    terminal = cases[2].state
    continuing = dataclasses.replace(terminal, game=terminal.game.copy())
    continuing.game[sj.GAME_SCORES : sj.GAME_SCORES + 2] = 0
    return [cases[0].state, terminal, continuing]
