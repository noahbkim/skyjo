import pytest

from skyjo.analytics.comparisons import summarize_paired_games


def game(deal, seats, scores, **fields):
    margin = scores[seats.index("control")] - scores[seats.index("variant")]
    return {
        "seed": deal,
        "seats": seats,
        "cumulative_scores": scores,
        "control_minus_variant": margin,
        "variant_win_credit": float(margin > 0) + 0.5 * (margin == 0),
        **fields,
    }


SEATS = ("control", "variant")


def test_swapped_deals_and_round_weighting_across_unordered_blocks():
    rows = [
        game(3, SEATS, [20, 16], round_scores=[[10, 6], [10, 10]]),
        game(5, SEATS, [7, 7], round_scores=[7, 7]),
        game(5, SEATS[::-1], [9, 5], round_behavior={"rounds": 3}),
        game(3, SEATS[::-1], [1, 9], round_behavior={"rounds": 4}),
    ]
    # Each input block started numbering its games at index zero.
    result = summarize_paired_games(dict(row, seed_index=0) for row in rows)
    assert result == {
        "game_count": 4,
        "pairs": 2,
        "variant_wins": 2,
        "ties": 1,
        "control_wins": 1,
        "variant_win_fraction": 0.625,
        "win_credit_ci95": [0.25, 1.0],
        "bootstrap_seed": 0,
        "bootstrap_draws": 10_000,
        "control_minus_variant_margin": 2.0,
        "rounds": 10,
        "control_minus_variant_points_per_round": 0.8,
        "control_minus_variant_points_per_round_ci95": [-1.0, 2.0],
    }

    del rows[0]["round_scores"]
    legacy = summarize_paired_games(rows)
    assert legacy["rounds"] is None
    assert legacy["control_minus_variant_points_per_round"] is None
    assert legacy["control_minus_variant_points_per_round_ci95"] is None
    assert legacy["control_minus_variant_margin"] == 2.0


def test_each_bootstrap_draw_weights_margin_by_its_total_rounds():
    # Three short tied deals and one long winning deal, in both seats.
    rows = [
        game(deal, seats, [0, 0], round_behavior={"rounds": 1})
        for deal in range(3)
        for seats in (SEATS, SEATS[::-1])
    ] + [
        game(3, SEATS, [20, 0], round_behavior={"rounds": 10}),
        game(3, SEATS[::-1], [0, 20], round_behavior={"rounds": 10}),
    ]
    result = summarize_paired_games(rows, seed=42)
    assert result["bootstrap_seed"] == 42
    # The upper percentile draws the winning deal three times and a tie once.
    # Their totals are 120 points in 62 rounds; averaging deal rates gives 1.5.
    assert result["control_minus_variant_points_per_round_ci95"] == [0, 120 / 62]


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 11},  # Missing seat swap on two distinct deals
        {"seats": SEATS},  # Same game counted twice
        {"seats": ["variant", "variant"]},
        {"variant_win_credit": 0.5},
        {"control_minus_variant": 4},
        {"round_scores": [[9, 1], [2, 4]]},
        {"round_behavior": {"rounds": 0}},
    ],
)
def test_invalid_pairs_and_inconsistent_outcomes_raise(change):
    first = game(10, SEATS, [5, 9])
    second = game(10, SEATS[::-1], [9, 5])
    with pytest.raises(ValueError):
        summarize_paired_games([first, {**second, **change}])
