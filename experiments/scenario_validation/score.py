"""Compare raw two-player policies against exact decisions and matched controls."""

import hashlib
import json
from collections import defaultdict
from itertools import batched
from pathlib import Path

import numpy as np
import torch
import typer

from experiments.endgame_validation.metrics import mean_by_deal
from skyjo.engine import game
from skyjo.experiments.contestants import load_model
from skyjo.experiments.selfplay_bank import immutable_json
from skyjo.learning.predictor import LocalPredictor, greedy_policy_action
from skyjo.simulation.decisions import validate_probabilities

from . import panel
from .endings import units


def decision(state, prediction, grouped):
    policy = prediction.policy
    validate_probabilities(state, policy)
    return {
        "choice": greedy_policy_action(state, policy, group_actions=grouped),
        "policy": policy.tolist(),
        "actor_value": float(prediction.value[game.get_player(state)]),
    }


def exact_metrics(row, action, objective):
    label = row["labels"][objective]
    totals = units(objective, np.asarray(label["totals"], dtype=np.int64))
    i = row["legal"].index(action["choice"])
    delta = int(totals.max() - totals[i])
    # One point per unit of margin, or half a win per unit of credit.
    scale = 1 if objective == "margin" else 50
    return {
        "consequential": bool(np.ptp(totals)),
        "optimal_pct": 100 * int(delta == 0),
        "optimal_mass_pct": 100 * sum(action["policy"][a] for a in label["optimal"]),
        "regret_points" if objective == "margin" else "regret_pp": scale
        * delta
        / row["assignments"],
    }


def tactical_metrics(row, action):
    # The same slots are tracked on the split board, where they no longer clear.
    placement = action.get("after_take", action)
    target = placement["choice"] in row["moves"]
    mass = sum(placement["policy"][a] for a in row["moves"])
    metrics = {}
    if row["family"] == "offer":
        take = action["choice"] == game.MASK_TAKE
        metrics.update(take_pct=100 * int(take), forced_placement_pct=100 * int(target))
        target = target and take
        mass *= action["policy"][game.MASK_TAKE]
    return dict(metrics, chosen_pct=100 * int(target), mass_pct=100 * mass)


def evaluate(model, cases):
    if model.players != 2:
        raise ValueError("Scenario validation requires a two-player checkpoint")
    predictor = LocalPredictor(model, max_batch_size=256, fixed_eval_mode=True)
    grouped = model.policy_normalization == "groups"
    for batch in batched(cases, 256):
        states = [panel.decode(row["state"]) for row in batch]
        held = [
            game.take(s)
            for s, row in zip(states, batch, strict=True)
            if row["family"] == "offer"
        ]
        followups = iter(zip(held, predictor.evaluate(held), strict=True))
        for row, state, pred in zip(
            batch, states, predictor.evaluate(states), strict=True
        ):
            if row["legal"] != np.flatnonzero(game.actions(state)).tolist():
                raise ValueError(f"Invalid action mask at {row['id']}")
            action = decision(state, pred, grouped)
            if row["family"] == "offer":
                action["after_take"] = decision(*next(followups), grouped)
            if "labels" in row:
                metrics = {k: exact_metrics(row, action, k) for k in row["labels"]}
            else:
                metrics = tactical_metrics(row, action)
            yield {"id": row["id"], **action, "metrics": metrics}


def aggregate(cell):
    """One pointwise bootstrap interval per metric, resampling entire deals."""
    seeds, values = zip(*cell, strict=True)
    keys = tuple(values[0])
    stats = mean_by_deal([[x[k] for k in keys] for x in values], seeds)
    return {
        "n": len(cell),
        "deals": len(set(seeds)),
        **dict(zip(keys, stats, strict=True)),
    }


def summarize(cases, predictions):
    cells = defaultdict(list)
    matched = defaultdict(dict)
    for row, output in zip(cases, predictions, strict=True):
        if row["id"] != output["id"]:
            raise ValueError("Misaligned predictions")
        seed = row["deal_seed"]
        metrics = output["metrics"]
        if "labels" in row:
            stage = "placement" if row["phase"].startswith("place") else "draw_or_take"
            for objective, values in metrics.items():
                if values["consequential"]:
                    cell = {k: v for k, v in values.items() if k != "consequential"}
                    cells[f"{objective}/{stage}"].append((seed, cell))
            continue
        key = row["family"], row["rank"]
        if row["condition"] == "natural":
            cells[f"{key[0]}/natural/{key[1]}"].append((seed, metrics))
        else:
            matched[*key, row["anchor"], seed][row["condition"]] = metrics

    contrasts = defaultdict(dict)
    for (family, rank, anchor, seed), pair in matched.items():
        a, b = pair["intact"], pair["split"]
        sign = -1 if family.endswith("giveaway") else 1
        change = {
            "choice_effect_pp": sign * (a["chosen_pct"] - b["chosen_pct"]),
            "mass_effect_pp": sign * (a["mass_pct"] - b["mass_pct"]),
        }
        contrasts[family, anchor, seed][rank] = change
        cells[f"{family}/matched/{rank}"].append(
            (
                seed,
                {
                    **{f"intact_{k}": v for k, v in a.items()},
                    **{f"split_{k}": v for k, v in b.items()},
                    **change,
                },
            )
        )
    for (family, _, seed), ranks in contrasts.items():
        cells[f"{family}/effect_10_minus_2"].append(
            (seed, {key: x - ranks[2][key] for key, x in ranks[10].items()})
        )
    return {name: aggregate(cell) for name, cell in cells.items()}


def score(checkpoint: Path, output: Path, dataset: Path = panel.DATASET):
    """Write per-position policy decisions, values and deal-level estimates."""
    if output.exists():
        raise FileExistsError(output)
    manifest, cases = panel.load(dataset)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = load_model(checkpoint)
        predictions = list(evaluate(model, cases))
        summary = summarize(cases, predictions)
    finally:
        torch.set_num_threads(threads)
    immutable_json(
        output,
        {
            "panel_sha256": manifest["sha256"],
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "policy_normalization": model.policy_normalization,
            "bootstrap": {"deals": 10000, "seed": 20261208},
            "summary": summary,
            "predictions": predictions,
        },
    )
    print(json.dumps({k: v for k, v in summary.items() if k.count("/") == 1}, indent=2))


if __name__ == "__main__":
    typer.run(score)
