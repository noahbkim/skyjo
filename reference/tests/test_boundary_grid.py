"""Numerical contracts for the offline score lattice."""

import numpy as np
import pytest
from scipy.special import expit

from skyjo.learning.boundary_grid import BoundaryGrid, fit_grid


def test_grid_interpolates_logits_preserves_starter_advantage_and_clamps(tmp_path):
    # A plane on nonuniform knots: logit = 1 - own/10 + opponent/20.
    knots = np.array([-10, 0, 20])
    logits = 1 - knots[:, None] / 10 + knots[None, :] / 20
    model = BoundaryGrid(knots, logits, True)
    scores = np.array([[-5, 10], [0, 0], [-30, 50], [10, -5]])
    expected = expit([2, 1, 3, -0.25])
    predictions = model.predict(scores)
    np.testing.assert_allclose(predictions[:, 0], expected)
    np.testing.assert_array_equal(predictions.sum(axis=1), np.ones(4))
    assert predictions[1, 0] > 0.5
    path = tmp_path / "grid.npz"
    model.save(path)
    np.testing.assert_array_equal(BoundaryGrid.load(path).predict(scores), predictions)


def test_constrained_fit_is_monotonic_inside_and_outside_the_grid():
    axis = np.array([-10, 0, 100])
    own, opponent = np.meshgrid(axis, axis, indexing="ij")
    scores = np.column_stack((own.ravel(), opponent.ravel()))
    probability = expit(-scores[:, 0] / 30 + scores[:, 1] / 25 + 0.3)
    targets = np.column_stack((probability, 1 - probability))
    fit = fit_grid(scores, targets, knots=axis, monotonic=True, curvature_weight=0.01)
    assert fit.diagnostics["success"]
    assert fit.diagnostics["constraint_violation"] <= 1e-8
    assert np.mean((fit.model.predict(scores) - targets) ** 2) < 1e-6
    dense = np.linspace(-30, 130, 71)
    x, y = np.meshgrid(dense, dense, indexing="ij")
    probabilities = fit.model.predict(np.column_stack((x.ravel(), y.ravel())))[
        :, 0
    ].reshape(x.shape)
    assert np.diff(probabilities, axis=0).max() <= 1e-8
    assert np.diff(probabilities, axis=1).min() >= -1e-8


def test_failed_optimization_cannot_return_a_model():
    with pytest.raises(ValueError, match="Invalid grid fit"):
        fit_grid(
            np.array([[0, 0], [80, 20]]),
            np.array([[1, 0], [0, 1]]),
            knots=[-50, 0, 100],
            monotonic=True,
            curvature_weight=0.01,
            maxiter=1,
        )


def test_monotonic_fit_rejects_an_unconstrained_surface_that_breaks_order():
    with pytest.raises(ValueError, match="monotonicity"):
        BoundaryGrid(np.array([-50, 0, 100]), np.arange(9).reshape(3, 3), True)
