"""Opt-in monitoring protocol; defaults never reference local research artifacts."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RoutineValidationConfig:
    enabled: bool = False
    components: bool = True
    lags: tuple[int, ...] = (1, 5)
    games: int = 256
    workers: int = 8
    threads: int = 1
    seed: int = 2026110309
    boundary_samples: int = 10
    policy_temperature: float = 1.0
    greedy_policy_interval: int = 5
    tactical: bool = True
    tactical_directory: str | None = None
    tactical_budgets: tuple[int, ...] = (32, 512)
    tactical_seeds: int = 2
    ordinary_panel: str | None = None
    fixed_score_panel: str | None = None

    def __post_init__(self):
        for name in ("enabled", "components", "tactical"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"validation.routine.{name} must be boolean")
        for name in ("lags", "tactical_budgets"):
            values = tuple(getattr(self, name))
            if (
                not values
                or len(set(values)) != len(values)
                or any(type(v) is not int or v < 1 for v in values)
            ):
                raise ValueError(
                    f"validation.routine.{name} requires unique positive integers"
                )
            object.__setattr__(self, name, values)
        for name in (
            "games",
            "workers",
            "threads",
            "boundary_samples",
            "tactical_seeds",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"validation.routine.{name} must be positive")
        if self.games % 2:
            raise ValueError("Validation games must form complete seat pairs")
        if (
            type(self.policy_temperature) not in (int, float)
            or not math.isfinite(self.policy_temperature)
            or self.policy_temperature < 0
        ):
            raise ValueError(
                "Validation policy temperature must be finite and nonnegative"
            )
        if (
            type(self.greedy_policy_interval) is not int
            or self.greedy_policy_interval < 0
        ):
            raise ValueError("Validation greedy policy interval must be nonnegative")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Validation seed must fit a uint32")
        for name in ("tactical_directory", "ordinary_panel", "fixed_score_panel"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"validation.routine.{name} must be a path or null")
