"""Game-cluster confidence intervals from the additive statistics of hosted replays."""

from collections import defaultdict

import numpy as np

from .player_metrics import PHASES

_RESAMPLES = 10_000
_SEED = 20261206
_MOVE_METRICS = ("agreement_pct", "avg_loss_pp", "avg_signed_gap_pp")
_MOVE_TOTALS = ("decisions", "agreements", "loss", "gap")


def _attach(row: dict, names: tuple[str, ...], totals: np.ndarray) -> int:
    """Each game supplies a denominator followed by the numerators that share it."""
    contributing = totals[totals[:, 0] > 0]
    n = len(contributing)
    row.setdefault("game_counts", {}).update(dict.fromkeys(names, n))
    intervals = row.setdefault("intervals", {})
    intervals.update(dict.fromkeys(names))
    if n < 2:
        return n

    rates = contributing[:, 1:] / contributing[:, :1]
    varying = ~np.isclose(rates.min(axis=0), rates.max(axis=0), rtol=1e-14, atol=0)
    if not varying.any():
        return n

    rng = np.random.default_rng(_SEED)
    estimates = np.empty((_RESAMPLES, len(names)))
    # Bound the temporary array of sampled games even for a long site history.
    batch_size = max(1, min(256, 50_000 // n))
    for start in range(0, _RESAMPLES, batch_size):
        batch = estimates[start : start + batch_size]
        indices = rng.integers(n, size=(len(batch), n))
        sums = contributing[indices].sum(axis=1)
        batch[:] = sums[:, 1:] / sums[:, :1]
    bounds = np.quantile(estimates, (0.025, 0.975), axis=0)
    for k in np.flatnonzero(varying):
        intervals[names[k]] = bounds[:, k].tolist()
    return n


def _add_group(row: dict, games: list[dict]) -> None:
    finals = [
        (g["game_point_diff"] is not None, g["game_point_diff"] or 0) for g in games
    ]
    rounds = [(g["scored_rounds"], g["round_point_diff_sum"]) for g in games]
    _attach(
        row, ("avg_game_point_diff",), np.asarray(finals, dtype=float).reshape(-1, 2)
    )
    _attach(
        row, ("avg_round_point_diff",), np.asarray(rounds, dtype=float).reshape(-1, 2)
    )

    all_moves = np.zeros((len(games), len(_MOVE_TOTALS)))
    for phase in PHASES.values():
        stats = [g["phases"][phase] for g in games]
        phase_totals = np.asarray(
            [[counts.get(k, 0) for k in _MOVE_TOTALS] for counts in stats], dtype=float
        ).reshape(-1, len(_MOVE_TOTALS))
        phase_totals[:, 1:] *= 100  # Match the percentage and pp units in the report.
        all_moves += phase_totals
        phase_row = row["phases"][phase]
        phase_row["contributing_games"] = _attach(
            phase_row, _MOVE_METRICS, phase_totals
        )
    _attach(row, _MOVE_METRICS, all_moves)


def add_intervals(report: dict, games: list[dict]) -> None:
    """Attach pointwise 95% percentile intervals, retaining whole games on each draw."""
    ordered = sorted(games, key=lambda g: g["game_id"])
    by_player = defaultdict(list)
    for game in ordered:
        by_player[game["player"]].append(game)
    _add_group(report["pooled"], ordered)
    for row in report["players"]:
        _add_group(row, by_player[row["player"]])
    report["uncertainty"] = {
        "method": "Pointwise percentile bootstrap of whole games",
        "confidence_level": 0.95,
        "resamples": _RESAMPLES,
        "seed": _SEED,
        "resampling_unit": "game",
        "denominator": "Resample the contributing games and recompute each ratio of sums.",
        "pooled": "Draw games from the combined sample across all players.",
        "missing_interval": "Fewer than two contributing games or identical observed rates across games.",
        "conditioning": "Fixed recorded moves, CP13 and search evaluations.",
    }
