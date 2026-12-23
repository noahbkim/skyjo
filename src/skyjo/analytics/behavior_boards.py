"""Frozen opening, drawn-card, and recorded eight-pair behavioral probes."""

import json
from importlib.resources import files

import numpy as np

from skyjo.engine import game as sj

from .behavior_cases import ProbeCase


def _fixture(name: str) -> dict:
    return json.loads(files(__package__).joinpath("behavior_data", name).read_text())


def _unpack(data: dict) -> sj.Skyjo:
    # Fixtures store one card index per visible/hidden/cleared board slot.
    board = np.asarray(data["board"], dtype=np.intp)
    table = np.zeros(
        (sj.PLAYER_COUNT, sj.ROW_COUNT, sj.COLUMN_COUNT, sj.FINGER_SIZE),
        dtype=np.int16,
    )
    table[: len(board)] = np.eye(sj.FINGER_SIZE, dtype=np.int16)[board]
    state = sj.Skyjo(
        game=np.asarray(data["game"], dtype=np.int16),
        table=table,
        deck=np.asarray(data["deck"], dtype=np.int16),
        players=len(board),
        turn=data["turn"],
        countdown=data["countdown"],
    )
    sj.validate(state)
    return state


def _opening_cases() -> list[ProbeCase]:
    cases = []
    for discard in (-1, 9):
        for opponent in (0, 10):
            for geometry in ("unplayed", "below", "right"):
                chooser = "first" if geometry == "unplayed" else "second"
                block = (
                    f"opening-{chooser}-discard{discard}-opponent{opponent}-{geometry}"
                )
                for first in range(-2, 13):
                    state = sj.new(players=2, top=discard + sj.CARD_0)
                    order = (
                        (first, opponent) if chooser == "first" else (opponent, first)
                    )
                    for face in order:
                        state = sj.reveal_first_card(
                            sj.preordain(state, face + sj.CARD_0)
                        )
                    if chooser == "second":
                        row, col = (1, 0) if geometry == "below" else (0, 1)
                        state = sj.reveal_second_card(
                            sj.preordain(state, sj.CARD_P6), row, col
                        )
                    cases.append(
                        ProbeCase(
                            id=f"{block}-first{first}",
                            family="opening",
                            block=block,
                            state=state,
                            tags={
                                "first_card": first,
                                "chooser": chooser,
                                "discard": discard,
                                "opponent_first": opponent,
                                "opponent_geometry": geometry,
                                "opponent_second": 6 if chooser == "second" else None,
                            },
                            events={"below": (sj.MASK_FLIP_SECOND_BELOW,)},
                            search=(
                                first in (2, 10)
                                and opponent == 0
                                and discard == 9
                                and geometry in ("unplayed", "below")
                            ),
                        )
                    )
    return cases


def _draw_events(state: sj.Skyjo) -> dict[str, tuple[int, ...]]:
    board = sj.get_table(state)[0].argmax(axis=-1)
    offer = sj.get_top(state)
    legal = tuple(map(int, np.flatnonzero(sj.actions(state))))
    keep = tuple(a for a in legal if a >= sj.MASK_REPLACE)
    visible, hidden, clear = [], [], []
    for action in keep:
        row, col = divmod(action - sj.MASK_REPLACE, sj.COLUMN_COUNT)
        destination = hidden if board[row, col] == sj.FINGER_HIDDEN else visible
        destination.append(action)
        if board[row, col] != offer and np.count_nonzero(board[:, col] == offer) == 2:
            clear.append(action)
    return {
        "keep": keep,
        "keep_visible": tuple(visible),
        "keep_hidden": tuple(hidden),
        "keep_clear": tuple(clear),
        "flip": tuple(a for a in legal if a < sj.MASK_REPLACE),
    }


def _draw_cases() -> list[ProbeCase]:
    cases = []
    for index, row in enumerate(_fixture("draw_boards.json")["positions"]):
        source_game = row["source_game"]
        block = f"draw-{source_game}"
        base = _unpack(row["state"])
        own_hidden = sj.get_facedown_count(base)
        for state, probability in sj.chance_outcomes(base, sj.MASK_DRAW):
            incoming = sj.get_top(state) - sj.CARD_0
            cases.append(
                ProbeCase(
                    id=f"{block}-card{incoming}",
                    family="draw",
                    block=block,
                    state=state,
                    tags={
                        "incoming": incoming,
                        "source_game": source_game,
                        "round": row["round"],
                        "cohort_row": row["cohort_row"],
                        "archive_row": row["archive_row"],
                        "own_hidden": own_hidden,
                        "draw_probability": probability,
                    },
                    events=_draw_events(state),
                    search=(index in (0, 3) and incoming in (2, 3, 4)),
                )
            )
    return cases


def _replay_cases() -> list[ProbeCase]:
    fixture = _fixture("eight_pair_replay.json")
    cases = []
    for row in fixture["positions"]:
        frame = row["frame"]
        base = _unpack(row["state"])
        if frame == 8:
            stage, state, events = "take", base, {"take": (sj.MASK_TAKE,)}
        elif frame == 9:
            stage, state = "create_pair", sj.take(base)
            events = {"make_pair": (sj.MASK_REPLACE + 4, sj.MASK_REPLACE + 8)}
        else:
            stage = "pair"
            # Branch *before* the recorded draw, preserving its discarded predecessor.
            state = sj.apply_action(sj.preordain(base, sj.CARD_P12), sj.MASK_DRAW)
            breaks = (sj.MASK_REPLACE, sj.MASK_REPLACE + sj.COLUMN_COUNT)
            draws = _draw_events(state)
            events = {
                "break_pair": breaks,
                "flip": draws["flip"],
                "elsewhere": tuple(a for a in draws["keep"] if a not in breaks),
            }
        third = sj.get_finger(state, 2, 0)
        tags = {
            "stage": stage,
            "turn": sj.get_turn(state),
            "frame": frame,
            "base_frame": row["base_frame"],
            "round": fixture["source"]["round"],
            "incoming": sj.get_top(state) - sj.CARD_0,
            "own_hidden": sj.get_facedown_count(state),
            "third": "hidden" if third == sj.FINGER_HIDDEN else str(third - sj.CARD_0),
            "buried_eights": int(base.game[sj.GAME_DISCARDS + sj.CARD_P8]),
            "unseen_eights": int(base.deck[sj.CARD_P8]),
            "observed_source": row["observed_source"],
            "observed_offer": row["observed_offer"],
            "same_as_recorded": stage != "pair"
            or (row["observed_source"] == "draw" and row["observed_offer"] == 12),
            "recorded_action": row["recorded_action"],
            "recorded_search": row["recorded_search"],
            "recording": fixture["source"]["recording"],
            "recording_sha256": fixture["source"]["recording_sha256"],
            "recording_prefix_sha256": fixture["source"]["recording_prefix_sha256"],
            "recorded_checkpoint_sha256": fixture["source"]["checkpoint_sha256"],
        }
        cases.append(
            ProbeCase(
                id=f"replay-eight-frame{frame}",
                family="replay",
                block="recorded-eight-pair",
                state=state,
                tags=tags,
                events=events,
                search=frame in (8, 9, 45, 49),
            )
        )
    return cases


def board_cases() -> list[ProbeCase]:
    """Build explicit public states without reading any private run directories."""
    return [*_opening_cases(), *_draw_cases(), *_replay_cases()]
