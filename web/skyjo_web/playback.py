"""Public, fixed-seat pictures of the AI's visible moves on the table."""

from copy import deepcopy

from skyjo.engine import game as sj


def card_value(card):
    if card == sj.FINGER_HIDDEN:
        return "hidden"
    if card == sj.FINGER_CLEARED:
        return "cleared"
    return None if card is None else int(card) - 2


def table_picture(state, human_seat, previous_discard=None):
    current = sj.get_player(state)
    boards = [
        [
            [
                card_value(sj.get_finger(state, row, column, (seat - current) % 2))
                for column in range(sj.COLUMN_COUNT)
            ]
            for row in range(sj.ROW_COUNT)
        ]
        for seat in (human_seat, 1 - human_seat)
    ]
    top = card_value(sj.get_top(state))
    held, discard = None, top
    if not sj.get_round_over(state):
        phase = sj.get_action(state)
        if phase == sj.ACTION_FLIP_OR_REPLACE:
            held = top if current == human_seat else "hidden"
            discard = previous_discard
        elif phase == sj.ACTION_REPLACE:
            held, discard = top, None
    hidden = sum(row.count("hidden") for board in boards for row in board)
    return {
        "boards": boards,
        "draw_count": max(0, int(sj.get_draw_count(state)) - hidden),
        "discard_card": discard,
        "held_card": held,
    }


def _step(kind, text, after, *, cell=None, column=None):
    return {
        "kind": kind,
        "text": text,
        "after": after,
        "seat": 1,
        "cell": cell,
        "column": column,
    }


def _board_action(state, action, picture, rng):
    opening = action in (sj.MASK_FLIP_SECOND_BELOW, sj.MASK_FLIP_SECOND_RIGHT)
    replacing = action >= sj.MASK_REPLACE
    if opening:
        row, col = (1, 0) if action == sj.MASK_FLIP_SECOND_BELOW else (0, 1)
    else:
        row, col = divmod(
            action - (sj.MASK_REPLACE if replacing else sj.MASK_FLIP), sj.COLUMN_COUNT
        )
    location = f"row {row + 1}, column {col + 1}"
    old = picture["boards"][1][row][col]
    # Engine samples the revealed/displaced card first. Read that same public
    # outcome from a copy of the pre-action stream. A subsequent column clear
    # or end_round() can replace the discard before the final state is recorded.
    revealed = (
        card_value(sj.randomize(state, rng=rng).pending_card)
        if old == "hidden"
        else old
    )
    picture = deepcopy(picture)
    picture["held_card"] = None
    if replacing:
        placed = card_value(sj.get_top(state))
        picture["discard_card"] = revealed
        kind = "replace"
        text = f"Placed {placed} at {location} and discarded {revealed}"
        text += " from that face-down slot." if old == "hidden" else "."
    elif opening:
        placed = revealed
        kind, text = "opening", f"Revealed its opening {placed} at {location}."
    else:
        placed = revealed
        picture["discard_card"] = card_value(sj.get_top(state))
        kind, text = (
            "flip",
            f"Discarded {picture['discard_card']} and flipped {placed} at {location}.",
        )
    board = picture["boards"][1]
    board[row][col] = placed
    steps = [_step(kind, text, picture, cell=[row, col])]
    if all(line[col] == placed for line in board):
        picture = deepcopy(picture)
        for line in picture["boards"][1]:
            line[col] = "cleared"
        picture["discard_card"] = placed
        steps.append(
            _step(
                "clear",
                f"Cleared three {placed} cards from column {col + 1}.",
                picture,
                column=col,
            )
        )
    return steps


def _round_end_text(previous, final):
    parts = ["The round ended. All remaining cards are face up."]
    for seat, (old, new) in enumerate(
        zip(previous["boards"], final["boards"], strict=True)
    ):
        for col in range(sj.COLUMN_COUNT):
            if old[0][col] != "cleared" and new[0][col] == "cleared":
                label = "Your" if seat == 0 else "The AI’s"
                parts.append(f"{label} column {col + 1} cleared during scoring.")
    return " ".join(parts)


def play_ai_turn(session, human_seat, revision):
    if session.human_turn or sj.get_round_over(session.state):
        return None
    picture = table_picture(session.state, human_seat)
    recap = {
        "revision": revision,
        "round": session.recording.frames[-1].round_number,
        "before": picture,
        "steps": [],
    }
    while not session.human_turn and not sj.get_round_over(session.state):
        before = session.state
        rng = deepcopy(session.streams.environment)
        session.advance(session.propose(diagnostics=False))
        action = session.recording.frames[-2].action
        after = table_picture(
            session.state, human_seat, previous_discard=picture["discard_card"]
        )
        if action == sj.MASK_DRAW:
            steps = [_step("draw", "Drew a face-down card from the deck.", after)]
        elif action == sj.MASK_TAKE:
            steps = [
                _step(
                    "take",
                    f"Took {card_value(sj.get_top(before))} from the discard pile.",
                    after,
                )
            ]
        else:
            steps = _board_action(before, action, picture, rng)
        if sj.get_round_over(session.state):
            steps.append(
                _step("round_end", _round_end_text(steps[-1]["after"], after), after)
            )
        else:
            # The committed outcome includes deck recycling and any column clear.
            steps[-1]["after"] = after
        recap["steps"].extend(steps)
        picture = after
    return recap
