"""Search-target sampling and two-player starter curve invariants."""

import numpy as np
import pytest
import torch

from skyjo.learning.boundary_inference import (
    fixed_seat_values,
    load_boundary_model,
    model_from_payload,
)
from skyjo.learning.branch_sampling import alternative_probabilities
from skyjo.learning.score_surface import SmoothScoreSurface, StarterScoreSurface


def test_preserve_group_visit_mass_and_exclude_equivalent_moves():
    groups = [0, 0, 1, 1, 2, 3, -1]
    visits = np.array([156, 156, 60, 60, 70, 10, 0]) / 512
    expected = [0, *(0.95 * np.array([0.6, 0.35, 0.05]) + 0.05 / 3)]
    for played in (0, 1):
        np.testing.assert_allclose(
            alternative_probabilities(groups, played, visits), expected
        )
    # Self-play may sample a runner-up. The most visited move stays eligible.
    p = alternative_probabilities(groups, 4, visits)
    assert p[2] == 0 and p[0] > p[1] > p[3]


def test_uniform_floor_and_no_remaining_visits():
    f = alternative_probabilities
    np.testing.assert_allclose(f([0, 1, 2, 2], 0, [1, 0, 0, 0]), [0, 0.5, 0.5])
    np.testing.assert_allclose(f([0, 1, 2], 0, [0.9, 0.1, 0]), [0, 0.975, 0.025])
    np.testing.assert_array_equal(f([0, 1], 1, [0, 1]), [1, 0])
    assert f([0, 0], 0, [0.5, 0.5]).size == 0
    for bad in (None, [1, -0.5, 0.5], [0.8, 0.1, 0.1], [0.7, 0.1, 0]):
        with pytest.raises(ValueError):
            f([0, 1, -1], 0, bad)


def test_new_starter_surface_loads_alone_and_bundled(tmp_path):
    from skyjo.learning.checkpoint import CHECKPOINT_FORMAT

    head = StarterScoreSurface((0.5, 1.0, 1.4, 2.0, 0, 0.4, 0, 0.4))
    payload = head.payload()
    standalone = tmp_path / "surface.pth"
    torch.save(payload, standalone)
    assert load_boundary_model(standalone, 2) == head
    assert (
        model_from_payload({"format": CHECKPOINT_FORMAT, "boundary_value": payload}, 2)
        == head
    )
    with pytest.raises(ValueError):
        model_from_payload({**payload, "bonus_width": 1}, 2)
    for k, value in [(0, 0.49), (4, 0.41), (6, -0.01), (7, np.nan)]:
        params = list(head.parameters)
        params[k] = value
        with pytest.raises(ValueError):
            StarterScoreSurface(tuple(params))


def test_starter_surface_preserves_order_symmetry_and_constant_case():
    scores = np.array([[a, b] for a in range(-25, 100) for b in range(-25, 100)])
    slopes = (0.8, 1.1, 1.4, 2.0)
    constant = SmoothScoreSurface((*slopes, 0.09))
    nested = StarterScoreSurface((*slopes, 0.09, 0.09, 0.09, 0.09))
    curve = StarterScoreSurface((*slopes, 0.01, 0.08, 0.1, 0.2))
    for turn in (0, 1):
        who = np.full(len(scores), turn)
        p = fixed_seat_values(curve, scores, who)
        q = fixed_seat_values(curve, scores[:, ::-1], 1 - who)
        np.testing.assert_allclose(p, q[:, ::-1], atol=1e-7)
        np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-7)
        grid = p[:, 0].reshape(125, 125)
        assert np.all(np.diff(grid, axis=0) < 0)
        assert np.all(np.diff(grid, axis=1) > 0)
        np.testing.assert_array_equal(
            fixed_seat_values(constant, scores, who),
            fixed_seat_values(nested, scores, who),
        )
    opening, late = fixed_seat_values(curve, [[0, 0], [95, 95]], [0, 0])
    assert 0.5 < opening[0] < late[0]
