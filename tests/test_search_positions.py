"""Check frozen decisions and exact scores independently of the original checkpoint."""

import numpy as np
import pytest
from helpers import FrozenCase, load_cases
from test_mcts_core import UniformEvaluator

from skyjo.engine import game
from skyjo.experiments.terminal_benchmark import enumerate_one_hidden
from skyjo.search.evaluator import NextDealEvaluator
from skyjo.search.mcts import SearchConfig
from skyjo.search.runner import search


def exact_action_values(state: game.Skyjo) -> dict[int, float]:
    """Integrate terminal cards and, if needed, the same player's final placement."""
    actor = game.get_player(state)
    if state.countdown == 1:
        result = {}
        for action in game.get_actions(state):
            values, terminal, weights = enumerate_one_hidden(state, int(action))
            if not terminal.all():
                raise ValueError("Exact benchmark reference requires terminal outcomes")
            result[int(action)] = float(weights @ values[:, actor])
        return result
    if state.countdown != 2 or list(game.get_actions(state)) != [
        game.MASK_DRAW,
        game.MASK_TAKE,
    ]:
        raise ValueError("Expected a final placement or final draw-or-take decision")
    prepared = game.prepare_draw_pile(state)
    if prepared.deck.sum() <= 1:
        raise ValueError("Exact draw reference needs two unseen cards")
    take = max(exact_action_values(game.apply_action(state, game.MASK_TAKE)).values())
    draw = 0.0
    for card in np.flatnonzero(prepared.deck):
        drawn = game.apply_action(game.preordain(prepared, int(card)), game.MASK_DRAW)
        draw += float(prepared.deck[card] / prepared.deck.sum()) * max(
            exact_action_values(drawn).values()
        )
    return {game.MASK_DRAW: draw, game.MASK_TAKE: take}


def recorded_selection(case: FrozenCase) -> dict:
    """Re-evaluate persisted action statistics without rerunning the model."""
    rows = case.metadata["recorded_actions"]
    visit = max(rows, key=lambda row: row["visits"])
    value = max(
        (row for row in rows if row["value"] is not None), key=lambda row: row["value"]
    )
    return {
        "case": case.name,
        "visit_choice": visit["action"],
        "value_choice": value["action"],
        "value_advantage": value["value"] - visit["value"],
    }


@pytest.mark.parametrize(
    "name,score_before,score_after", [("giveaway_9", 22, 4), ("giveaway_12", 50, 26)]
)
def test_recorded_giveaway_enables_clear_despite_hidden_card_randomness(
    name, score_before, score_after
):
    _, cases = load_cases()
    case = next(c for c in cases if c.name == name)
    assert game.get_score(case.state, 1) == score_before
    for seed in range(8):
        state = case.state
        for action in case.metadata["clear_sequence"]:
            state = game.apply_action(state, action, rng=np.random.default_rng(seed))
        # The original opponent rotates back to relative seat1 after their clear.
        assert state.table[1, :, 3, game.FINGER_CLEARED].all()
        assert game.get_score(state, 1) == score_after
        assert state.countdown is not None


def test_saved_visits_and_values_distinguish_the_two_failure_modes():
    source, cases = load_cases()
    first, second = [recorded_selection(c) for c in cases if c.cohort == "tactical"]
    assert (
        source["checkpoint_sha256"]
        == "dcbe5ec51a529460de5c8f6ad91d37fcdef5e0e83f183474832976c3be5d976f"
    )
    assert (first["visit_choice"], first["value_choice"]) == (18, 21)
    assert first["value_advantage"] == pytest.approx(0.013392865657806396)
    assert (second["visit_choice"], second["value_choice"]) == (27, 27)


def test_frozen_exact_endgame_references_still_match_engine_outcomes():
    _, cases = load_cases()
    exact = [c for c in cases if c.metadata.get("exact_action_values")]
    assert len(exact) == 17
    for case in exact:
        expected = {
            int(a): value for a, value in case.metadata["exact_action_values"].items()
        }
        assert exact_action_values(case.state) == pytest.approx(expected), case.name


def test_exact_endgame_search_spends_budget_and_returns_legal_policies():
    _, cases = load_cases()
    case = next(c for c in cases if c.cohort == "exact_terminal")
    evaluator = UniformEvaluator()
    boundary = NextDealEvaluator(evaluator)
    samples = []

    class CountBoundary:
        def evaluate(self, states, rng):
            samples.extend(states)
            return boundary.evaluate(states, rng)

    result = search(
        case.state,
        evaluator,
        32,
        config=SearchConfig(boundary_samples=2, after_state_evaluate_all_children=True),
        boundary_evaluator=CountBoundary(),
        temperature=0.0,
        rng=np.random.default_rng(17),
    )
    assert sum(result.summary.visits) == 32
    assert len(samples) >= 32
    expected = case.metadata["exact_action_values"]
    for policy in (result.action_probabilities, result.training_policy):
        assert policy.sum() == pytest.approx(1)
        assert all(str(a) in expected for a in np.flatnonzero(policy))
    choice = int(result.action_probabilities.argmax())
    assert exact_action_values(case.state)[choice] == pytest.approx(
        expected[str(choice)]
    )
