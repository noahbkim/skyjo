"""Concise, producer-written experiment milestones."""

from datetime import datetime
from pathlib import Path


def append_activity(path: Path, message: str) -> None:
    stamp = datetime.now().astimezone()
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            f"{stamp:%Y-%m-%d %H:%M:%S %Z}  {' '.join(message.splitlines())}\n"
        )


def fields(values, specs):
    return " | ".join(
        f"{label} {values[k]:{fmt}}"
        for k, label, fmt in specs
        if values.get(k) is not None
    )


def game_message(cp, metrics):
    return f"CP{cp} training games (pre-fit actor) | " + fields(
        metrics,
        (
            ("generation/games", "games", ","),
            ("round/score/mean", "points/player-round", ".1f"),
            ("round/clears/mean", "clears/player-round", ".3f"),
            ("round/no_progress_rate", "stalled rounds", ".1%"),
            ("round/turns/mean", "turns/round", ".1f"),
            ("game/rounds/mean", "rounds/game", ".2f"),
            ("game_mean/game_length", "decisions/game", ".0f"),
            ("action/take/rate", "take", ".1%"),
            ("action/flip/rate", "flip", ".1%"),
            ("action/replace_face_down/rate", "replace hidden", ".1%"),
        ),
    )


def event_message(event):
    kind, metrics, progress = event["kind"], event["metrics"], event["progress"]
    context = event.get("context", {})
    cp = progress.get("iteration")
    if kind == "generation_completed":
        return game_message(context["generation_iteration"], metrics)
    if kind == "training" and cp is not None:
        return f"CP{cp} fit | " + fields(
            metrics,
            (
                ("loss/total_loss", "loss", ".3f"),
                ("loss/policy_loss", "policy CE", ".3f"),
                ("policy/all/target_kl", "policy KL", ".3f"),
                ("loss/outcome_value_loss", "value MSE", ".3f"),
                ("loss/round_raw_score_mae_points", "score MAE", ".2f"),
                ("training/optimizer_steps", "updates", ","),
                ("training/learn_rate_end", "end LR", "g"),
            ),
        )
    if kind == "concept_checks":
        return (
            f"CP{cp} heuristics | target actions "
            f"{metrics['target_action_matches']}/{metrics['example_count']} | "
            + fields(
                metrics,
                (
                    ("mean_target_probability", "target probability", ".1%"),
                    ("heuristic_value_mse", "heuristic value MSE", ".3f"),
                ),
            )
        )
    if kind == "iteration_completed":
        return (
            f"CP{cp} complete | "
            + fields(
                progress,
                (
                    ("generated_games", "cumulative games", ","),
                    ("optimizer_steps", "cumulative updates", ","),
                ),
            )
            + " | "
            + fields(metrics, (("replay/positions", "positions in replay", ","),))
        )
    if kind == "replay_prefit_completed":
        return "Replay prefit complete | " + fields(
            context,
            (
                ("optimizer_steps", "updates", ","),
                ("mean_total_loss", "loss", ".3f"),
            ),
        )
    if (
        kind == "evaluation"
        and context.get("split") == "validation"
        and "optimizer_steps" in progress
    ):
        return f"Validation at {progress['optimizer_steps']:,} updates | " + fields(
            metrics,
            (
                ("policy_loss", "policy CE", ".3f"),
                ("policy_kl", "policy KL", ".3f"),
                ("outcome_value_loss", "value MSE", ".3f"),
                ("total_loss", "loss", ".3f"),
            ),
        )
    return context.get("activity_message")


def faceoff_message(label, games, win_credit, interval, point_margin):
    low, high = interval
    message = f"{label} | {games:,} games | win credit {win_credit:.1%} (95% CI {low:.1%}–{high:.1%})"
    if point_margin is not None:
        message += f" | point advantage {point_margin:+.1f}"
    return message
