"""Exact final-response decisions, optimizing each objective independently."""

from math import perm

import numpy as np

from experiments.endgame_validation.oracle import (
    MAX_HIDDEN,
    credit_units,
    placement_distribution,
)
from skyjo.engine import game


def placements(state):
    """Return integer totals in legal action order. Omit unsafe full-game labels."""
    weights, ours, theirs = placement_distribution(state)

    def counts(a, b):
        return np.column_stack([weights @ event for event in (a < b, a == b, a > b)])

    result = {"round": counts(ours, theirs), "margin": weights @ (theirs - ours)}
    prior = game.get_game_scores(state)
    ours, theirs = ours + prior[0], theirs + prior[1]
    if np.all((ours >= 100) | (theirs >= 100)):
        result["game"] = counts(ours, theirs)
    return result


def units(objective, totals):
    return totals if objective == "margin" else credit_units(totals)


def acquisition(state):
    """Score DRAW and TAKE, allowing adaptation only to the observed rank.

    TAKE leaves an extra unused card, so each hidden assignment is repeated
    pool - hidden times. This gives both actions the same integer denominator.
    """
    if (state.players, state.countdown, state.pending_card, game.get_action(state)) != (
        2,
        2,
        None,
        game.ACTION_DRAW_OR_TAKE,
    ):
        raise ValueError("Expected a public two-player final draw or take")
    hidden = int(game.get_table(state)[..., game.FINGER_HIDDEN].sum())
    pool = int(state.deck.sum())
    if hidden > MAX_HIDDEN or pool <= hidden:
        raise ValueError("Hidden limit exceeded or draw may require recycling")

    def best(held):
        return {key: x[units(key, x).argmax()] for key, x in placements(held).items()}

    take = best(game.take(state))
    draw = {key: np.zeros_like(x) for key, x in take.items()}
    for rank in np.flatnonzero(state.deck):
        choices = best(game.draw(game.preordain(state, int(rank))))
        # Even one continuing outcome under a suboptimal placement disqualifies
        # the entire game objective at the acquisition decision.
        if "game" not in choices:
            draw.pop("game", None)
        for key in draw:
            draw[key] += int(state.deck[rank]) * choices[key]
    result = {key: np.stack((draw[key], take[key] * (pool - hidden))) for key in draw}
    if not np.all(result["round"].sum(axis=1) == perm(pool, hidden + 1)):
        raise ValueError("Incomplete draw-or-take distribution")
    return result


def labels(state, objective):
    """Return exact labels, omitting a match ending if any branch continues."""
    phase = game.get_action(state)
    totals = (
        acquisition(state) if phase == game.ACTION_DRAW_OR_TAKE else placements(state)
    )
    if objective not in totals:
        return None
    legal = np.flatnonzero(game.actions(state))
    labels = {}
    for key in ("round", "margin") if objective == "round" else ("game",):
        values = units(key, totals[key])
        labels[key] = {
            "totals": totals[key].tolist(),
            "optimal": legal[values == values.max()].tolist(),
        }
    return {
        "family": objective,
        "phase": {
            game.ACTION_DRAW_OR_TAKE: "draw_or_take",
            game.ACTION_FLIP_OR_REPLACE: "place_after_draw",
            game.ACTION_REPLACE: "place_after_take",
        }[phase],
        "assignments": int(totals["round"][0].sum()),
        "labels": labels,
    }
