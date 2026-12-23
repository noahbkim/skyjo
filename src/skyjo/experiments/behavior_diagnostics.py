"""Run portable checkpoint comparisons on the frozen two-player behavior suite."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from skyjo.analytics.behavior_probes import (
    case_record,
    evaluate_model,
    load_suite,
    pair_placements,
    score_contrasts,
    summarize,
)
from skyjo.engine import game
from skyjo.learning.predictor import LocalPredictor
from skyjo.search.batching import evaluate_concurrently
from skyjo.search.configuration import SearchConfig
from skyjo.search.runner import search_steps

from .contestants import load_model

SEARCH_CONFIG = SearchConfig(
    c_puct=1.0, fpu_reduction=0.0, group_root_noise=False, target_strategy="visits"
)
ITERATIONS = 512
SEEDS = (0, 1, 2, 3)


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _dump_line(stream, obj):
    stream.write(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")


def _trial(label, case, stage, state, events, evaluator, seed, iterations):
    result = yield from search_steps(
        state,
        evaluator,
        iterations,
        config=SEARCH_CONFIG,
        temperature=0,
        rng=np.random.default_rng(seed),
    )
    view = result.summary
    chosen = int(result.action_probabilities.argmax())
    shares = view.visits.astype(float) / view.visits.sum()
    slot_shares = view.groups.distribute(shares)
    prior = result.roots[0].model_prediction.policy
    groups = [
        {
            "actions": list(members),
            "prior": float(view.model_priors[i]),
            "visits": int(view.visits[i]),
            "visit_share": float(shares[i]),
            "selected": chosen in members,
            "q": float(view.q[i]) if view.available[i] else None,
        }
        for i, members in enumerate(view.groups.members)
    ]
    return {
        "model": label,
        "id": case.id,
        "family": case.family,
        "stage": stage,
        "seed": seed,
        "selected": chosen,
        "groups": groups,
        "actor": game.get_player(state),
        "actor_win": float(view.state_value[view.player]),
        "exact_win": case.tags.get("exact_win"),
        "events": {
            name: {
                "prior": sum(float(prior[a]) for a in members),
                "visit_share": sum(float(slot_shares[a]) for a in members),
                "selected": chosen in members,
            }
            for name, members in events.items()
        },
    }


def search_panel(model, suite, label, *, iterations=ITERATIONS, seeds=SEEDS):
    """Yield compact records in fixed order. Every root owns a fresh tree and RNG."""
    evaluator = LocalPredictor(model, max_batch_size=128, fixed_eval_mode=True)
    for case in suite.cases:
        if not case.search:
            continue
        stages = [("root", case.state, case.events)]
        if case.family in ("build", "score_build"):
            state = game.apply_action(case.state, game.MASK_TAKE)
            stages.append(
                ("after_take", state, {"place_pair": pair_placements(case, state)})
            )
        tasks = (
            _trial(label, case, stage, state, events, evaluator, seed, iterations)
            for stage, state, events in stages
            for seed in seeds
        )
        yield from evaluate_concurrently(tasks, concurrency=16)


def _paired_differences(summaries):
    """Equal-weight matched-case contrasts on the common suite, in percentage points."""
    by_model = {}
    for label, items in summaries.items():
        by_model[label] = {
            (r["family"], r["metric"], tuple(sorted(r["tags"].items()))): r
            for r in items
        }
    labels = list(by_model)
    for i, previous in enumerate(labels):
        for current in labels[i + 1 :]:
            for key, right in by_model[current].items():
                left = by_model[previous][key]
                a, b = left["value"], right["value"]
                yield {
                    "before": previous,
                    "after": current,
                    "family": right["family"],
                    "metric": right["metric"],
                    "tags": right["tags"],
                    "paired_cases": right["n"],
                    "delta_pp": None if a is None or b is None else 100.0 * (b - a),
                }


def run_comparison(
    checkpoints: dict[str, Path], output: Path, search_labels: set[str]
) -> Path:
    if not checkpoints or not search_labels.issubset(checkpoints):
        raise ValueError(
            "Supply checkpoints and identify search models by their checkpoint labels"
        )
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    suite = load_suite()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "suite_version": suite.version,
        "suite_sha256": suite.sha256,
        "cases": len(suite.cases),
        "checkpoints": {},
        "search_labels": sorted(search_labels),
        "search": {
            "backend": "reference",
            "iterations": ITERATIONS,
            "seeds": SEEDS,
            "temperature": 0,
            "config": dataclasses.asdict(SEARCH_CONFIG),
        },
        "created": datetime.now(UTC).isoformat(),
        "status": "running",
    }
    _write(output / "manifest.json", manifest)
    rows, summaries, scores, searches = {}, {}, {}, []
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with (output / "positions.jsonl").open("w") as cases:
            for case in suite.cases:
                _dump_line(cases, case_record(case))
        with (
            (output / "policy.jsonl").open("w") as policies,
            (output / "search.jsonl").open("w") as trials,
        ):
            for label, path in checkpoints.items():
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                model = load_model(path)
                manifest["checkpoints"][label] = {
                    "path": str(path.resolve()),
                    "sha256": digest,
                    "policy_normalization": model.policy_normalization,
                    "parameters": sum(p.numel() for p in model.parameters()),
                }
                _write(output / "manifest.json", manifest)
                rows[label] = evaluate_model(model, suite)
                summaries[label] = summarize(rows[label])
                scores[label] = score_contrasts(rows[label])
                for row in rows[label]:
                    _dump_line(policies, dict(model=label, **row))
                policies.flush()
                if label in search_labels:
                    print(
                        f"{label}: running four paired 512-visit searches per selected position",
                        flush=True,
                    )
                    for trial in search_panel(model, suite, label):
                        _dump_line(trials, trial)
                        searches.append(trial)
                    trials.flush()
                print(f"{label}: completed", flush=True)
        _write(output / "summary.json", summaries)
        _write(output / "score-contrasts.json", scores)
        with (output / "checkpoint-differences.jsonl").open("w") as differences:
            for row in _paired_differences(summaries):
                _dump_line(differences, row)
        from skyjo.analytics.behavior_report import write_report

        write_report(output, summaries, rows, scores, searches)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        _write(output / "manifest.json", manifest)
        raise
    finally:
        torch.set_num_threads(threads)
    manifest.update(status="completed", search_trials=len(searches))
    _write(output / "manifest.json", manifest)
    return output / "report.md"
