"""Small deterministic helpers for gameplay tests."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from skyjo.engine import game as sj
from skyjo.search.evaluator import Prediction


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


FROZEN_POSITIONS = (
    Path(__file__).resolve().parents[1] / "configs/benchmarks/search_positions.json"
)


def load_cases(path: Path = FROZEN_POSITIONS) -> tuple[dict, list[FrozenCase]]:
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


SYMMETRIC_BOARD = (("H", 1, "H", "H"), ("H", "H", "H", 3), (1, "H", 2, 4))


RECYCLING_BOARD = (("H", 1, "H", "X"), (1, "H", 2, "X"), (1, 1, 3, "X"))


def board_state(
    board=SYMMETRIC_BOARD,
    *,
    phase=sj.ACTION_FLIP_OR_REPLACE,
    players=2,
    top=0,
    countdown=None,
    opponents_cleared=False,
    deck_counts=None,
):
    """Build a conserved state; numeric entries are card values, H/X are markers."""
    state = sj.new(players=players, top=top + 2)
    state.game[sj.GAME_ACTION : sj.GAME_ACTION + sj.ACTION_SIZE] = 0
    state.game[sj.GAME_ACTION + phase] = 1
    state.table[:players] = 0
    for player in range(players):
        for row in range(sj.ROW_COUNT):
            for column in range(sj.COLUMN_COUNT):
                value = "X" if player and opponents_cleared else board[row][column]
                if value == "H":
                    finger = sj.FINGER_HIDDEN
                elif value == "X":
                    finger = sj.FINGER_CLEARED
                else:
                    finger = value + 2
                state.table[player, row, column, finger] = 1
                if finger < sj.CARD_SIZE:
                    state.deck[finger] -= 1
    if deck_counts is not None:
        kept = np.zeros_like(state.deck)
        for value, count in deck_counts.items():
            kept[value + 2] = count
        assert np.all(kept <= state.deck)
        state.game[sj.GAME_DISCARDS : sj.GAME_DISCARDS + sj.CARD_SIZE] = (
            state.deck - kept
        )
        state.deck[:] = kept
    state = dataclasses.replace(state, countdown=countdown)
    assert sj.validate(state)
    return state


def with_slack(state, slack):
    """Move cards into discards until unseen minus hidden equals the given slack."""
    remaining = int(state.table[: state.players, :, :, sj.FINGER_HIDDEN].sum()) + slack
    deck = np.zeros_like(state.deck)
    for card, count in enumerate(state.deck):
        kept = min(remaining, int(count))
        deck[card] = kept
        remaining -= kept
    assert remaining == 0
    game = state.game.copy()
    game[sj.GAME_DISCARDS : sj.GAME_DISCARDS + sj.CARD_SIZE] += state.deck - deck
    result = dataclasses.replace(state, deck=deck, game=game)
    assert sj.validate(result)
    return result


def completed_round(hands, previous_scores, ending_player=0):
    """Build a scored round with one remaining column per player.

    Hands and prior totals are supplied in fixed player order.
    """
    players = len(hands)
    initial = sj.new(players=players, top=sj.CARD_P12)
    game = initial.game
    table = initial.table
    deck = initial.deck
    turn = players * 4 + ending_player
    game[sj.GAME_ACTION : sj.GAME_ACTION + sj.ACTION_SIZE] = 0
    game[sj.GAME_ACTION + sj.ACTION_DRAW_OR_TAKE] = 1
    game[sj.GAME_SCORES : sj.GAME_SCORES + players] = np.roll(
        previous_scores, -ending_player
    )
    game[sj.GAME_LAST_REVEALED_TURNS : sj.GAME_LAST_REVEALED_TURNS + players] = turn
    table[:players] = 0
    table[:players, :, :, sj.FINGER_CLEARED] = 1
    for relative_player in range(players):
        fixed_player = (relative_player + ending_player) % players
        for row, value in enumerate(hands[fixed_player]):
            card = value + 2
            table[relative_player, row, 0] = 0
            table[relative_player, row, 0, card] = 1
            deck[card] -= 1
    state = sj.Skyjo(
        game=game, table=table, deck=deck, players=players, turn=turn, countdown=0
    )
    assert sj.validate(state)
    return state


class UniformEvaluator:
    def evaluate(self, states):
        return [
            Prediction(
                np.full(state.players, 1 / state.players, dtype=np.float32),
                sj.actions(state).astype(np.float32) / sj.actions(state).sum(),
            )
            for state in states
        ]


def make_state():
    rng = np.random.default_rng(10)
    return sj.start_round(sj.new(players=2, top=sj.CARD_0), rng=rng)


class FixedEvaluator:
    def __init__(self, first_action=None, force_draw_path=False):
        self.states = []
        self.first_action = first_action
        self.force_draw_path = force_draw_path

    def evaluate(self, states):
        predictions = []
        for state in states:
            self.states.append(state)
            policy = sj.actions(state).astype(np.float32)
            if self.first_action is not None and len(self.states) == 1:
                policy.fill(0)
                policy[self.first_action] = 1
            elif self.force_draw_path:
                action = (
                    sj.MASK_DRAW
                    if sj.get_action(state) == sj.ACTION_DRAW_OR_TAKE
                    else sj.MASK_REPLACE + 1
                )
                assert policy[action]
                policy.fill(0)
                policy[action] = 1
            else:
                policy *= np.arange(1, sj.MASK_SIZE + 1, dtype=np.float32)
            predictions.append(
                Prediction(
                    np.full(state.players, 1 / state.players, dtype=np.float32),
                    policy / policy.sum(),
                )
            )
        return predictions
