"""Status: manual
Purpose: Score a two-player checkpoint on the frozen discard-count sweeps.
"""

import gzip
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from statistics import mean

import numpy as np
import torch
import typer

from skyjo.engine import game
from skyjo.experiments.contestants import ContestantConfig, load_model
from skyjo.experiments.selfplay_bank import immutable_json
from skyjo.learning.predictor import LocalPredictor, greedy_policy_action
from skyjo.simulation.recording import state_from_dict

DATASET = (
    Path(__file__).resolve().parents[2]
    / "data/validation/discard-counts-v1/positions.jsonl.gz"
)
V1_SHA256 = "221d5fab50924b4bdc1aef06ebe353c36b88adaaf23db81a3bf4ae4d44054e89"
GRID = DATASET.parents[1] / "discard-counts-v2/positions.jsonl.gz"
V2_SHA256 = "36a491529582a6e95d35ebf139b5bea80a91dd30d0c6fad58e650ea1c2b22977"


def load_cases(*, grid=False):
    dataset, digest = (GRID, V2_SHA256) if grid else (DATASET, V1_SHA256)
    encoded = gzip.decompress(dataset.read_bytes())
    if hashlib.sha256(encoded).hexdigest() != digest:
        raise ValueError(
            f"Frozen discard-count cases differ from {dataset.parent.name}"
        )
    return [json.loads(line) for line in encoded.splitlines()]


def grade_position(case, state, policy, choice, actor_value):
    target = case["target_action"]
    row = {key: case[key] for key in ("id", "family", "block", "level")}
    row.update(
        cohort=case["family"] + (f"_{case['offer']}" if "offer" in case else ""),
        next_target_probability=case["target_remaining"] / case["unseen"],
        target_policy=float(policy[target]),
        choice=choice,
        legal_policy=policy[case["legal_actions"]].tolist(),
        actor_value=float(actor_value),
    )
    if case["family"] == "clear_choice":
        other = case["other_action"]
        row.update(
            other_policy=float(policy[other]),
            other_clear_probability=float(state.deck[case["other_face"] + 2])
            / case["unseen"],
        )
    else:
        legal = case["legal_actions"]
        counts = np.asarray(case["outcome_counts"])
        credits = (counts[:, 0] + 0.5 * counts[:, 1]) / counts.sum(axis=1)
        best = float(credits.max())
        row.update(
            target_credit=float(credits[legal.index(target)]),
            best_credit=best,
            optimal_actions=[
                a for a, q in zip(legal, credits, strict=True) if q == best
            ],
            greedy_regret_pp=100 * (best - float(credits[legal.index(choice)])),
        )
    return row


def grade(model, cases):
    if model.players != 2:
        raise ValueError("Discard-count validation requires a two-player checkpoint")
    states = [state_from_dict(case["state"], 2) for case in cases]
    predictions = LocalPredictor(model, max_batch_size=64).evaluate(states)
    rows = []
    for case, state, prediction in zip(cases, states, predictions, strict=True):
        policy = prediction.policy
        choice = greedy_policy_action(
            state, policy, group_actions=model.policy_normalization == "groups"
        )
        rows.append(
            grade_position(
                case, state, policy, choice, prediction.value[game.get_player(state)]
            )
        )
    return rows


def summarize(rows):
    blocks = defaultdict(dict)
    for row in rows:
        blocks[row["block"]][row["level"]] = row
    contrasts = []
    groups = defaultdict(list)
    for block, levels in blocks.items():
        steps = sorted(
            levels.values(), key=lambda r: r["next_target_probability"], reverse=True
        )
        first, last = steps[0], steps[-1]
        contrast = {"block": block, "cohort": first["cohort"]}
        metrics = ["next_target_probability", "target_policy"]
        if "best_credit" in first:
            metrics += ["target_credit", "best_credit", "actor_value"]
            prediction, reference = "actor_value", "best_credit"
            if set(first["optimal_actions"]).isdisjoint(last["optimal_actions"]):
                contrast["chose_both_optima"] = all(
                    r["choice"] in r["optimal_actions"] for r in (first, last)
                )
        else:
            metrics += ["other_policy"]
            prediction, reference = "target_policy", "next_target_probability"
        decreasing = [(a, b) for a, b in pairwise(steps) if a[reference] > b[reference]]
        contrast["decreasing_steps"] = len(decreasing)
        contrast["predicted_falls"] = sum(
            a[prediction] > b[prediction] for a, b in decreasing
        )
        for metric in metrics:
            contrast[f"{metric}_drop_pp"] = 100 * (first[metric] - last[metric])
        contrasts.append(contrast)
        groups[first["cohort"]].append(contrast)

    summary = {}
    for cohort, pairs in groups.items():
        metrics = [k for k in pairs[0] if k.endswith("_drop_pp")]
        stats = {k: mean(p[k] for p in pairs) for k in metrics}
        stats["blocks"] = len(pairs)
        for key in ("decreasing_steps", "predicted_falls"):
            stats[key] = sum(p[key] for p in pairs)
        if "best_credit_drop_pp" in stats:
            stats["paired_value_change_mae_pp"] = mean(
                abs(p["actor_value_drop_pp"] - p["best_credit_drop_pp"]) for p in pairs
            )
            stats["mean_greedy_regret_pp"] = mean(
                mean(r["greedy_regret_pp"] for r in blocks[p["block"]].values())
                for p in pairs
            )
            switches = [
                p["chose_both_optima"] for p in pairs if "chose_both_optima" in p
            ]
            stats.update(switch_blocks=len(switches), correct_switches=sum(switches))
        else:
            stats["target_policy_fell_blocks"] = sum(
                p["target_policy_drop_pp"] > 0 for p in pairs
            )
        summary[cohort] = stats
    return summary, contrasts


def evaluate_search(model, cases, *, settlement_samples_per_visit, boundary_checkpoint):
    from native_backend.poc.backend import native
    from native_backend.poc.inference import Inference
    from native_backend.poc.search import action_policy, make_batch
    from native_backend.poc.state import pack

    settings_path = (
        Path(__file__).resolve().parents[1] / "endgame_validation/search.json"
    )
    settings = json.loads(settings_path.read_bytes())
    settings["settlement_samples_per_visit"] = settlement_samples_per_visit
    head = Path(boundary_checkpoint).resolve() if boundary_checkpoint else None
    settings["boundary_value_checkpoint"] = str(head) if head else None
    config = ContestantConfig.from_search_settings(settings)
    evaluate = Inference(model, backend="native", boundary_checkpoint=head)
    states = [state_from_dict(c["state"], 2) for c in cases]
    packed = [pack(s) for s in states]
    repeats = []
    for seed in range(4):
        rows = []
        for start in range(0, len(states), 24):
            batch = packed[start : start + 24]
            trees = make_batch(len(batch), config.search, config.iterations)
            for slot, state in enumerate(batch):
                trees.set(slot, state, np.random.default_rng(seed), evaluate.boundary)
            while len(trees.done()) < len(batch):
                inputs = trees.advance()
                if len(inputs[0]):
                    trees.submit(*evaluate(*inputs))
            for slot in range(len(batch)):
                i = start + slot
                result = trees.result(slot)
                if result["visits"].sum() != config.iterations:
                    raise ValueError(f"Incomplete search for {cases[i]['id']}")
                choice = int(action_policy(result, config.temperature).argmax())
                actor = game.get_player(states[i])
                row = grade_position(
                    cases[i],
                    states[i],
                    result["target"],
                    choice,
                    result["value"][actor],
                )
                legal = cases[i]["legal_actions"]
                row["group_visits"] = result["visits"][legal].tolist()
                rows.append(row)
        summary, contrasts = summarize(rows)
        repeats.append(
            {"seed": seed, "summary": summary, "contrasts": contrasts, "rows": rows}
        )
        print(f"Completed {len(rows)} searches at seed {seed}", flush=True)
    return {
        "settings": asdict(config),
        "boundary_sha256": hashlib.sha256(head.read_bytes()).hexdigest()
        if head
        else None,
        "native_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        "native_verification": evaluate.verification,
        "repeats": repeats,
    }


def score(
    checkpoint: Path,
    output: Path,
    *,
    search: bool = False,
    grid: bool = False,
    settlement_samples_per_visit: int = 1,
    boundary_checkpoint: Path | None = None,
):
    """Score raw policy and value, optionally adding four seeded searches per position."""
    checkpoint, output = Path(checkpoint), Path(output)
    torch.set_num_threads(1)
    if settlement_samples_per_visit < 1:
        raise ValueError("Settlement samples per visit must be positive")
    if not search and (
        boundary_checkpoint is not None or settlement_samples_per_visit != 1
    ):
        raise ValueError("Settlement settings apply only with search")
    model = load_model(checkpoint, device="cpu")
    cases = load_cases(grid=grid)
    rows = grade(model, cases)
    summary, contrasts = summarize(rows)
    result = {
        "dataset_sha256": V2_SHA256 if grid else V1_SHA256,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "summary": summary,
        "contrasts": contrasts,
        "rows": rows,
    }
    if search:
        result["search"] = evaluate_search(
            model,
            cases,
            settlement_samples_per_visit=settlement_samples_per_visit,
            boundary_checkpoint=boundary_checkpoint,
        )
    immutable_json(output, result)
    print(json.dumps(summary, indent=2))
    if search:
        print(f"Saved raw scores and four 512-visit search repeats to {output}")
    return summary


if __name__ == "__main__":
    typer.run(score)
