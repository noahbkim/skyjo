import numpy as np
import pytest
import torch
from poc.search import action_policy, search

from skyjo.engine import game as sj
from skyjo.search.configuration import SearchConfig
from skyjo.search.evaluator import Prediction
from skyjo.search.runner import search as reference_search


class StableEvaluator:
    """Batch-independent, nonuniform predictions derived from visible state."""

    def evaluate(self, states):
        result = []
        for state in states:
            difference = (
                sj.get_score(state, 1)
                - sj.get_score(state, 0)
                + 0.4 * (state.game[35] - state.game[34])
            )
            v = 0.5 + 0.4 * np.tanh(difference / 60)
            value = np.roll(np.array([v, 1 - v], np.float32), state.turn % 2)
            policy = sj.actions(state).astype(np.float32) * np.linspace(
                1, 2, 28, dtype=np.float32
            )
            policy /= policy.sum()
            result.append(Prediction(value, policy))
        return result


def positions():
    rng = np.random.default_rng(839)
    state = sj.start_round(sj.new(players=2, rng=rng), rng=rng)
    found = []
    while len(found) < 24:
        if (
            state.turn % 9 == 0
            or state.countdown is not None
            or sj.get_action(state) == 0
        ):
            found.append(state)
        state = sj.apply_action(
            state, int(rng.choice(np.flatnonzero(sj.actions(state)))), rng=rng
        )
        if sj.get_round_over(state):
            state = (
                sj.start_round(sj.new(players=2, rng=rng), rng=rng)
                if sj.get_game_over(state)
                else sj.start_next_round(state, rng=rng)
            )
    return found


@pytest.mark.parametrize(
    "budget,noise,group_noise",
    [(32, 0.0, False), (128, 0.25, False), (512, 0.25, True)],
)
def test_search_matches_reference_statistics_policies_and_rng(
    budget, noise, group_noise
):
    config = SearchConfig(
        c_puct=1.0,
        fpu_reduction=0.1,
        dirichlet_epsilon=noise,
        group_root_noise=group_noise,
        target_strategy="visits",
    )
    evaluator = StableEvaluator()
    for i, state in enumerate(positions()):
        a, b = np.random.default_rng(i + 19), np.random.default_rng(i + 19)
        ref = reference_search(
            state, evaluator, budget, config=config, temperature=0.25, rng=a
        )
        fast = search(state, evaluator, budget, config, b)
        reps = list(ref.summary.actions)
        np.testing.assert_array_equal(
            fast["visits"][reps], ref.summary.visits, err_msg=f"position {i}"
        )
        np.testing.assert_allclose(
            fast["values"][reps], ref.summary.values, atol=1e-7, rtol=1e-7
        )
        np.testing.assert_allclose(
            fast["value"], ref.summary.state_value, atol=1e-7, rtol=1e-7
        )
        np.testing.assert_array_equal(fast["target"], ref.training_policy)
        np.testing.assert_array_equal(
            action_policy(fast, 0.25), ref.action_probabilities
        )
        assert a.bit_generator.state == b.bit_generator.state, i


@pytest.mark.parametrize("target_strategy", ["legacy", "visits"])
def test_interactive_player_matches_reference_decision(
    rich_checkpoint, target_strategy
):
    from poc.player import NativeSearchPlayer

    from skyjo.experiments.contestants import ContestantConfig, load_model, prepare
    from skyjo.simulation.decisions import get_decision

    config = SearchConfig(
        target_strategy=target_strategy,
        uniform_group_priors=True,
        dirichlet_epsilon=0.25,
    )
    model = load_model(rich_checkpoint)
    reference = prepare(
        ContestantConfig(iterations=2, temperature=0, search=config), model=model
    ).player(np.random.default_rng(19))
    native = NativeSearchPlayer(
        model, 2, config=config, temperature=0, rng=np.random.default_rng(19)
    )
    # Seat two chooses a slot among several symmetry groups. Two visits leave
    # some child values unknown, and root noise changes the effective prior.
    deal = np.random.default_rng(0)
    state = sj.start_round(sj.new(players=2, rng=deal), rng=deal)
    for action in (
        sj.MASK_FLIP_SECOND_BELOW,
        sj.MASK_FLIP_SECOND_BELOW,
        sj.MASK_TAKE,
        sj.MASK_REPLACE,
        sj.MASK_DRAW,
    ):
        state = sj.apply_action(state, action, rng=deal)
    assert sj.get_player(state) == 1
    expected = get_decision(reference, state)
    initial_rng = native.rng.bit_generator.state
    actual = get_decision(native, state)
    np.testing.assert_array_equal(actual.probabilities, expected.probabilities)
    np.testing.assert_array_equal(actual.training_policy, expected.training_policy)
    assert native.rng.bit_generator.state == reference.rng.bit_generator.state

    for section, reference_section in zip(
        actual.diagnostics, expected.diagnostics, strict=True
    ):
        assert section.title == reference_section.title
        assert section.columns == reference_section.columns
        assert section.row_actions == reference_section.row_actions
        assert reference_section.metrics.items() <= section.metrics.items()
        for row, expected_row in zip(section.rows, reference_section.rows, strict=True):
            assert row == pytest.approx(expected_row, abs=2e-6)

    # Displaying the table must not consume another prediction or random draw.
    evaluated_positions = native.inference.positions
    native.rng.bit_generator.state = initial_rng
    plain = get_decision(native, state, diagnostics=False)
    assert not plain.diagnostics
    np.testing.assert_array_equal(plain.probabilities, actual.probabilities)
    assert native.inference.positions == 2 * evaluated_positions
    assert native.rng.bit_generator.state == reference.rng.bit_generator.state


def test_native_interactive_auxiliaries_use_only_the_root_forward():
    from poc.player import NativeSearchPlayer

    from skyjo.learning.skynet import RichBoardEquivariantSkyNet

    model = RichBoardEquivariantSkyNet(
        (2, 3, 4, 17),
        (69,),
        (2,),
        (28,),
        torch.device("cpu"),
        embedding_dimensions=8,
        global_state_embedding_dimensions=16,
        num_heads=2,
        auxiliary_objectives={"round_raw_score": 1.0, "round_doubled": 1.0},
    )
    with torch.no_grad():
        model.auxiliary_heads["round_raw_score"].weight.zero_()
        model.auxiliary_heads["round_raw_score"].bias.copy_(torch.tensor([0.25, 0.5]))
        model.auxiliary_heads["round_doubled"].weight.zero_()
        model.auxiliary_heads["round_doubled"].bias.copy_(torch.tensor([0.0, -2.0]))
    native = NativeSearchPlayer(
        model, 8, config=SearchConfig(), temperature=0, rng=np.random.default_rng(19)
    )
    state = sj.apply_action(
        positions()[0], sj.MASK_FLIP_SECOND_RIGHT, rng=np.random.default_rng(0)
    )
    assert sj.get_player(state) == 1

    batch_sizes = []
    with model.register_forward_hook(
        lambda module, inputs, output: batch_sizes.append(len(inputs[0]))
    ):
        for diagnostics in (True, False, True):
            decision = native.get_decision(state, diagnostics=diagnostics)
            if diagnostics:
                initial = next(
                    s
                    for s in decision.diagnostics
                    if s.title == "Initial model predictions"
                )
                points = initial.columns.index("Raw round points")
                doubled = initial.columns.index("Doubling probability")
                assert [row[points] for row in initial.rows] == [72.0, 36.0]
                assert [row[doubled] for row in initial.rows] == pytest.approx(
                    [1 / (1 + np.exp(2.0)), 0.5]
                )
            else:
                assert not decision.diagnostics
    # The first root shares its forward with native verification. The quiet
    # decision and the leaves of all three searches run entirely in C++.
    assert batch_sizes == [1, 1]
