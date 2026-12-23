from dataclasses import replace

from skyjo_web.move_grading import MoveGrade, grade_moves

from skyjo.engine import game as sj


def test_final_reply_grades_equivalent_wins_and_a_certain_loss_from_seat_two():
    # CP13 has closed on 99 + 4. The human is on 90, holds -2 and the last
    # hidden card must be a 1. Replacing either 12 wins 101–103; replacing the
    # hidden card instead loses 112–103. Each tuple describes one column.
    state = sj.new(players=2, top=sj.CARD_N2)
    for player, columns in enumerate((((12, 12, 0), (0, 0, None)), ((1, 1, 2),))):
        state.table[player] = 0
        state.table[player, :, len(columns) :, sj.FINGER_CLEARED] = 1
        for column, faces in enumerate(columns):
            for row, face in enumerate(faces):
                rank = sj.FINGER_HIDDEN if face is None else face + 2
                state.table[player, row, column, rank] = 1
                if face is not None:
                    state.deck[rank] -= 1
    buried = state.deck.copy()
    buried[sj.CARD_P1] = 0
    state.deck[:] -= buried
    state.game[sj.GAME_DISCARDS : sj.GAME_DISCARDS + sj.CARD_SIZE] = buried
    state.game[sj.GAME_SCORES : sj.GAME_SCORES + 2] = (90, 99)
    state.game[sj.GAME_ACTION : sj.GAME_ACTION + sj.ACTION_SIZE] = 0
    state.game[sj.GAME_ACTION + sj.ACTION_REPLACE] = 1
    state = replace(state, turn=1, countdown=1)
    assert sj.validate(state) and sj.get_player(state) == 1

    winning = sj.MASK_REPLACE
    same_column = winning + sj.COLUMN_COUNT
    losing = sj.MASK_REPLACE + 2 * sj.COLUMN_COUNT + 1
    moves = [(state, action) for action in (winning, losing, same_column)]
    assert grade_moves(moves, branch_visits=8) == [
        MoveGrade(True, 0.0),
        MoveGrade(False, 1.0),
        MoveGrade(True, 0.0),
    ]
