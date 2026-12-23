"""The last player observes a drawn rank before choosing its placement."""

import dataclasses

import numpy as np

from experiments.endgame_validation.oracle import draw_take_counts
from experiments.skyjo_auxiliary.test_endings import _state
from skyjo.engine import game


def last_draw(scores):
    pool = np.zeros(15, dtype=int)
    pool[[4, 5, 14]] = [2, 1, 1]  # Two 2s, a 3 and a 12.
    state = _state(counts=pool, prior=scores, phase=game.ACTION_DRAW_OR_TAKE)
    return dataclasses.replace(state, countdown=2)


def test_draw_uses_the_best_placement_for_each_observed_rank():
    # A 2 clears the 2/4/2 column, a 3 clears 3/3/5, and a 12 always loses.
    # Across twelve ordered assignments the adaptive play wins four and ties two.
    np.testing.assert_array_equal(
        draw_take_counts(last_draw((88, 89))), [[4, 2, 6, 0], [0, 0, 12, 0]]
    )


def test_one_continuing_reveal_excludes_the_whole_draw_or_take_decision():
    # TAKE always ends this match. One placement after drawing a 2 can continue it.
    assert draw_take_counts(last_draw((82, 73))) is None
