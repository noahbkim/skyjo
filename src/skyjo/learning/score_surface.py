"""Two-player round continuation credit from a regularized smooth score curve."""

from dataclasses import dataclass

import numpy as np


def _score_effect(x, slopes):
    # Four positive piecewise slopes joined by smooth hinges.
    hinges = np.logaddexp(0, (x[..., None] - (25, 50, 75)) / 5)
    return x * slopes[0] / 25 + (hinges @ np.diff(slopes)) / 5


def _win_credits(effect, starters, bonus):
    logit0 = effect[:, 1] - effect[:, 0] + np.where(starters == 0, 1, -1) * bonus
    return np.exp(-np.logaddexp(0, np.column_stack((-logit0, logit0)))).astype(
        np.float32
    )


@dataclass(frozen=True)
class SmoothScoreSurface:
    parameters: tuple[float, ...]
    players = 2
    kind = "smooth_score_surface"

    def __post_init__(self):
        beta = np.asarray(self.parameters)
        if beta.shape != (5,) or not np.isfinite(beta).all() or (beta[:4] <= 0).any():
            raise ValueError(
                "Expected four positive score slopes and a finite starter intercept"
            )

    @classmethod
    def from_payload(cls, payload):
        if (
            payload["players"],
            payload["score_scale"],
            payload["knots"],
            payload["transition_width"],
        ) != (2, 25.0, [25, 50, 75], 5.0):
            raise ValueError("Unsupported smooth score surface basis")
        return cls(tuple(map(float, payload["parameters"])))

    def payload(self):
        return {
            "format": "skyjo.boundary-value",
            "version": 1,
            "players": 2,
            "kind": self.kind,
            "input_order": "next starter first, then cyclic seat order",
            "score_scale": 25.0,
            "knots": [25, 50, 75],
            "transition_width": 5.0,
            "parameters": list(self.parameters),
        }

    def fixed_seat_values(self, scores, starters):
        x = np.asarray(scores, dtype=float)
        starters = np.asarray(starters)
        slopes = np.asarray(self.parameters[:4])
        return _win_credits(_score_effect(x, slopes), starters, self.parameters[4])


@dataclass(frozen=True)
class StarterScoreSurface:
    """Two-player curve with a smooth, score-dependent next-starter bonus."""

    parameters: tuple[float, ...]
    players = 2
    kind = "smooth_starter_score_surface"

    def __post_init__(self):
        # The starter term changes by at most 3*0.4/(2*4*8) per score
        # point. Even the shallowest allowed score slope exceeds this.
        b = np.asarray(self.parameters, dtype=float)
        if (
            b.shape != (8,)
            or not np.isfinite(b).all()
            or (b[:4] < 0.5).any()
            or (b[4:] < 0).any()
            or (b[4:] > 0.4).any()
        ):
            raise ValueError(
                "Expected four monotone slopes and four bounded starter bonuses"
            )

    @classmethod
    def from_payload(cls, payload):
        model = cls(tuple(map(float, payload["parameters"])))
        if any(payload.get(k) != v for k, v in model.payload().items()):
            raise ValueError("Unsupported score-dependent starter basis")
        return model

    def payload(self):
        return {
            "format": "skyjo.boundary-value",
            "version": 1,
            "players": self.players,
            "kind": self.kind,
            "input_order": "next starter first, then cyclic seat order",
            "score_scale": 25.0,
            "knots": [25, 50, 75],
            "transition_width": 5.0,
            "bonus_width": 8.0,
            "parameters": list(map(float, self.parameters)),
        }

    def fixed_seat_values(self, scores, starters):
        x = np.asarray(scores, dtype=float)
        b = np.asarray(self.parameters, dtype=float)
        # Blend four bonus levels and average over both scores for seat symmetry.
        z = (x[..., None] - (25, 50, 75)) / 8
        weights = np.exp(-np.logaddexp(0, -z))
        bonus = b[4] + (weights @ np.diff(b[4:])).mean(axis=1)
        return _win_credits(_score_effect(x, b[:4]), np.asarray(starters), bonus)
