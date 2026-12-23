"""Pure reductions of game and training comparisons."""

from collections.abc import Iterable

import numpy as np

from skyjo.simulation.jobs import SEAT_ORDERS, GameJob

_BOOTSTRAP_DRAWS = 10_000


def _score(seats, scores) -> tuple[int, float]:
    margin = scores[seats.index("control")] - scores[seats.index("variant")]
    return margin, 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0


def game_outcome(job: GameJob, scores) -> dict:
    """Score a two-player comparison in variant perspective. Lower is better."""
    index, seed, seats = job
    margin, credit = _score(seats, scores)
    return {
        "seed": seed,
        "seed_index": index,
        "seats": list(seats),
        "cumulative_scores": list(scores),
        "variant_win_credit": credit,
        "control_minus_variant": margin,
    }


def summarize_match(games):
    if not games:
        raise ValueError("A match must contain completed games")
    return {
        "variant_win_fraction": float(
            np.mean([g["variant_win_credit"] for g in games])
        ),
        "control_minus_variant_margin": float(
            np.mean([g["control_minus_variant"] for g in games])
        ),
    }


def summarize(completed, control):
    pairs = []
    for child in completed:
        if child["variant"] == control:
            continue
        baseline = next(
            c
            for c in completed
            if c["variant"] == control and c["seed"] == child["seed"]
        )
        # Only common, unweighted errors are comparable across loss definitions.
        shared = child["validation"].keys() & baseline["validation"].keys()
        keys = [
            k
            for k in sorted(shared)
            if k != "total_loss"
            and "weighted" not in k
            and (k.endswith(("_loss", "_mae_points")) or k == "policy_kl")
        ]
        delta = {
            k: child["validation"][k] - baseline["validation"][k]
            for k in keys
            if child["validation"][k] is not None
            and baseline["validation"][k] is not None
        }
        pairs.append(
            {
                "variant": child["variant"],
                "seed": child["seed"],
                "control_run_id": baseline["run_id"],
                "variant_run_id": child["run_id"],
                "variant_minus_control": delta,
            }
        )
    averages = {}
    for variant in dict.fromkeys(c["variant"] for c in completed):
        selected = [c for c in completed if c["variant"] == variant]
        metrics = {}
        for key in sorted(set().union(*(c["validation"].keys() for c in selected))):
            values = [
                c["validation"][key]
                for c in selected
                if c["validation"].get(key) is not None
            ]
            if values:
                metrics[key] = {
                    "mean": float(np.mean(values)),
                    "seed_count": len(values),
                }
        paired = [p["variant_minus_control"] for p in pairs if p["variant"] == variant]
        deltas = (
            {
                key: float(np.mean([p[key] for p in paired if key in p]))
                for key in set().union(*paired)
            }
            if paired
            else {}
        )
        averages[variant] = {
            "validation": metrics,
            "paired_differences": deltas,
            **{
                key: float(np.mean([c[key] for c in selected]))
                for key in (
                    "training_seconds",
                    "evaluation_seconds",
                    "elapsed_seconds",
                    "sampled_positions",
                    "parameter_count",
                    "optimizer_steps",
                )
            },
        }
    return {
        "runs": completed,
        "paired_differences": pairs,
        "averages": averages,
        "interpretation": "Fixed-replay learning, not playing strength. Steps are matched; exposure and compute may differ. Weighted totals across different objectives are not rankings.",
    }


def paired_interval(scores: np.ndarray, seed: int) -> list[float]:
    # Pair credits and their paired differences have few distinct values.
    values, counts = np.unique(scores, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(
        len(scores), counts / len(scores), size=_BOOTSTRAP_DRAWS
    )
    return np.quantile(draws @ values / len(scores), [0.025, 0.975]).tolist()


def _points_per_round_interval(
    margins: np.ndarray, rounds: np.ndarray, seed: int
) -> list[float]:
    """Resample complete deals and recompute the ratio of sums in each draw."""
    rng = np.random.default_rng(seed)
    draws = np.empty(_BOOTSTRAP_DRAWS)
    # Keep at most about one million deal indices (or one full draw) in memory.
    batch_size = max(1, 1_000_000 // len(margins))
    for start in range(0, len(draws), batch_size):
        batch = draws[start : start + batch_size]
        indices = rng.integers(len(margins), size=(len(batch), len(margins)))
        batch[:] = margins[indices].sum(axis=1) / rounds[indices].sum(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def _score_pair(scores) -> bool:
    return (
        isinstance(scores, (list, tuple))
        and len(scores) == 2
        and all(type(score) is int for score in scores)
    )


def _round_count(game: dict) -> int | None:
    behavior = game.get("round_behavior", {})
    count = behavior.get("rounds") if isinstance(behavior, dict) else None
    if "round_behavior" in game and (type(count) is not int or count < 1):
        raise ValueError(f"Invalid round count for deal {game['seed']}")

    if "round_scores" in game:
        # First-round Python reports store one flat pair. Native captures may
        # store one pair per round, already charged and in fixed seat order.
        rows = game["round_scores"]
        if _score_pair(rows):
            rows = [rows]
        if (
            not isinstance(rows, (list, tuple))
            or not rows
            or not all(_score_pair(row) for row in rows)
            or list(map(sum, zip(*rows))) != list(game["cumulative_scores"])
            or (count is not None and count != len(rows))
        ):
            raise ValueError(f"Inconsistent round scores for deal {game['seed']}")
        count = len(rows)
    return count


def summarize_paired_games(games: Iterable[dict], *, seed: int = 0) -> dict:
    """Summarize one matchup, pairing swapped seats by the actual deal seed.

    Positive margins favor the variant. Points per round divides the total
    margin by completed rounds and is unavailable if any game lacks that count.
    Both intervals resample complete deals, conditional on the players.
    """
    games_by_deal: dict[int, dict[str, tuple[float, int, int | None]]] = {}
    wins = ties = 0
    for game in games:
        if not isinstance(game, dict):
            raise TypeError("Each game must be a record")
        deal = game.get("seed")
        seats = game.get("seats")
        if type(deal) is not int or deal < 0:
            raise ValueError(f"Invalid deal seed {deal!r}")
        if not isinstance(seats, (list, tuple)) or tuple(seats) not in SEAT_ORDERS:
            raise ValueError(f"Invalid seats for deal {deal}")
        pair = games_by_deal.setdefault(deal, {})
        if seats[0] in pair:
            raise ValueError(f"Duplicate seat assignment for deal {deal}")

        scores = game.get("cumulative_scores")
        if not _score_pair(scores):
            raise ValueError(f"Invalid cumulative scores for deal {deal}")
        margin, credit = _score(seats, scores)
        if (
            game.get("control_minus_variant") != margin
            or game.get("variant_win_credit") != credit
        ):
            raise ValueError(f"Recorded outcome disagrees with scores for deal {deal}")
        pair[seats[0]] = credit, margin, _round_count(game)
        wins += margin > 0
        ties += margin == 0

    if not games_by_deal:
        raise ValueError("A paired match must contain completed games")
    pair_credits, pair_margins, pair_rounds = [], [], []
    # A seeded bootstrap should reproduce the same draws for reordered inputs.
    for deal in sorted(games_by_deal):
        pair = games_by_deal[deal]
        if len(pair) != 2:
            raise ValueError(f"Missing swapped seat for deal {deal}")
        credits, margins, counts = zip(*pair.values(), strict=True)
        pair_credits.append(sum(credits) / 2)
        pair_margins.append(sum(margins))
        if None not in counts:
            pair_rounds.append(sum(counts))

    game_count = 2 * len(pair_credits)
    margin_sum = sum(pair_margins)
    rounds = per_round_ci = None
    if len(pair_rounds) == len(pair_margins):
        rounds = sum(pair_rounds)
        per_round_ci = _points_per_round_interval(
            np.array(pair_margins), np.array(pair_rounds), seed
        )
    return {
        "game_count": game_count,
        "pairs": len(pair_credits),
        "variant_wins": wins,
        "ties": ties,
        "control_wins": game_count - wins - ties,
        "variant_win_fraction": (wins + 0.5 * ties) / game_count,
        "win_credit_ci95": paired_interval(np.array(pair_credits), seed),
        "bootstrap_seed": seed,
        "bootstrap_draws": _BOOTSTRAP_DRAWS,
        "control_minus_variant_margin": margin_sum / game_count,
        "rounds": rounds,
        "control_minus_variant_points_per_round": margin_sum / rounds
        if rounds
        else None,
        "control_minus_variant_points_per_round_ci95": per_round_ci,
    }
