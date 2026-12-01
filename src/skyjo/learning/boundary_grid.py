"""Offline two-player lattice regression; independent of gameplay checkpoints."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit


def interpolation_weights(scores: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Bilinear interpolation in score space, with constant edge extrapolation."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite two-player scores")
    clipped = np.clip(scores, knots[0], knots[-1])
    cells = np.clip(
        np.searchsorted(knots, clipped, side="right") - 1, 0, len(knots) - 2
    )
    fractions = (clipped - knots[cells]) / (knots[cells + 1] - knots[cells])
    weights = np.zeros((len(scores), len(knots) ** 2))
    rows = np.arange(len(scores))
    for i in (0, 1):
        for j in (0, 1):
            indices = (cells[:, 0] + i) * len(knots) + cells[:, 1] + j
            weights[rows, indices] = (fractions[:, 0] if i else 1 - fractions[:, 0]) * (
                fractions[:, 1] if j else 1 - fractions[:, 1]
            )
    return weights


def _operators(knots):
    """Linear maps for favorable neighbor changes and slope curvature."""
    n = len(knots)
    basis = np.eye(n * n).reshape(n, n, n * n)
    changes = np.concatenate(
        (
            -np.diff(basis, axis=0).reshape(-1, n * n),
            np.diff(basis, axis=1).reshape(-1, n * n),
        )
    )
    widths = np.diff(knots / 100)
    slopes0 = np.diff(basis, axis=0) / widths[:, None, None]
    slopes1 = np.diff(basis, axis=1) / widths[None, :, None]
    curvature = np.concatenate(
        (
            np.diff(slopes0, axis=0).reshape(-1, n * n),
            np.diff(slopes1, axis=1).reshape(-1, n * n),
        )
    )
    return changes, curvature


@dataclass
class BoundaryGrid:
    knots: np.ndarray
    logits: np.ndarray
    monotonic: bool

    def __post_init__(self):
        self.knots = np.asarray(self.knots, dtype=np.float64)
        self.logits = np.asarray(self.logits, dtype=np.float64)
        if (
            self.knots.ndim != 1
            or len(self.knots) < 3
            or not np.isfinite(self.knots).all()
            or not (np.diff(self.knots) > 0).all()
            or self.logits.shape != (len(self.knots),) * 2
            or not np.isfinite(self.logits).all()
        ):
            raise ValueError("Invalid grid knots or logits")
        if self.monotonic and self.constraint_violation() > 1e-8:
            raise ValueError("Grid violates monotonicity")

    def predict(self, scores):
        probability = expit(
            interpolation_weights(scores, self.knots) @ self.logits.ravel()
        )
        return np.column_stack((probability, 1 - probability))

    def constraint_violation(self):
        changes, _ = _operators(self.knots)
        return float(max(0, -(changes @ self.logits.ravel()).min()))

    def save(self, path):
        np.savez_compressed(
            path, knots=self.knots, logits=self.logits, monotonic=self.monotonic
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(saved["knots"], saved["logits"], bool(saved["monotonic"]))


@dataclass
class GridFit:
    model: BoundaryGrid
    diagnostics: dict


def fit_grid(
    scores,
    targets,
    *,
    knots,
    monotonic,
    curvature_weight,
    ridge=1e-6,
    maxiter=2000,
    ftol=1e-10,
) -> GridFit:
    """Convex regularized logistic fit, with identical objectives for both grids."""
    start = perf_counter()
    knots = np.asarray(knots, dtype=np.float64)
    n = len(knots)
    model = BoundaryGrid(knots, np.zeros((n, n)), monotonic)
    weights = interpolation_weights(scores, knots)
    targets = np.asarray(targets, dtype=np.float64)
    if (
        not len(weights)
        or targets.shape != (len(weights), 2)
        or not np.isfinite(targets).all()
        or (targets < 0).any()
        or not np.allclose(targets.sum(axis=1), 1)
    ):
        raise ValueError("Expected matching winner-credit distributions")
    if curvature_weight < 0 or ridge < 0:
        raise ValueError("Regularization must be nonnegative")
    changes, curvature = _operators(knots)
    penalty = curvature_weight * (curvature.T @ curvature) / len(curvature)
    penalty += ridge * np.eye(n * n) / (n * n)

    def objective(logits):
        prediction = weights @ logits
        value = np.mean(np.logaddexp(0, prediction) - targets[:, 0] * prediction)
        gradient = weights.T @ (expit(prediction) - targets[:, 0]) / len(weights)
        return value + logits @ penalty @ logits, gradient + 2 * penalty @ logits

    result = minimize(
        objective,
        model.logits.ravel(),
        jac=True,
        method="SLSQP",
        constraints=[LinearConstraint(changes, 0, np.inf)] if monotonic else (),
        options={"maxiter": maxiter, "ftol": ftol},
    )
    violation = float(max(0, -(changes @ result.x).min()))
    diagnostics = {
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.nit),
        "objective": float(result.fun),
        "constraint_violation": violation,
        "curvature_weight": curvature_weight,
        "ridge": ridge,
        "maxiter": maxiter,
        "ftol": ftol,
        "training_seconds": perf_counter() - start,
    }
    if (
        not result.success
        or not np.isfinite(result.x).all()
        or (monotonic and violation > 1e-8)
    ):
        raise ValueError(f"Invalid grid fit: {diagnostics}")
    return GridFit(BoundaryGrid(knots, result.x.reshape(n, n), monotonic), diagnostics)
