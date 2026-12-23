"""Describe the engine's per-player reveal limit in the browser's seat order."""

import json
import zlib

from skyjo.engine import game as sj
from skyjo.simulation import recording


def round_progress(state: sj.Skyjo, human_seat: int) -> dict:
    players = state.players
    turn, current = sj.get_turn(state), sj.get_player(state)
    seat_order = (human_seat, 1 - human_seat)
    relative = [(seat - current) % players for seat in seat_order]
    markers = [int(sj.get_last_revealed_turns(state)[r]) for r in relative]
    latest = max(markers)
    # The automatic initial deal sets both markers to the round's starting turn.
    # That same timestamp belongs to the first chooser once their turn is complete.
    last_revealer = None
    if latest < turn:
        last_revealer = "human" if latest % players == human_seat else "ai"

    closer = ending_reason = doubled = None
    if sj.get_countdown(state) is not None:
        # Only two seats play on the web. During the other seat's final turn, the
        # closer acted one turn ago. At scoring, both turns have completed.
        trigger_turn = turn - (players if sj.get_round_over(state) else 1)
        closer_index = seat_order.index(trigger_turn % players)
        closer = ("human", "ai")[closer_index]
        elapsed_at_trigger = (trigger_turn - markers[closer_index]) // players
        ending_reason = (
            "no_progress"
            if elapsed_at_trigger > sj.NO_PROGRESS_TURN_THRESHOLD
            else "all_revealed"
        )
        if sj.get_round_over(state):
            _, multipliers = sj.get_round_score_components(state)
            doubled = [bool(multipliers[r]) for r in relative]

    return {
        "limit": sj.NO_PROGRESS_TURN_THRESHOLD,
        # The engine has not completed the current turn, including after draw/take.
        "turns_without_reveal": [
            max(0, (turn - 1 - last) // players) for last in markers
        ],
        "last_revealer": last_revealer,
        "closer": closer,
        "ending_reason": ending_reason,
        "doubled": doubled,
    }


def add_stored_progress(view, snapshot, human_seat):
    """Populate a cached pre-upgrade view from its matching private snapshot."""
    if "progress" not in view:
        last = json.loads(zlib.decompress(snapshot))["last"]
        view["progress"] = round_progress(
            recording.state_from_dict(last["state"], 2), human_seat
        )
    return view
