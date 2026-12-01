"""Chronological, paired-data comparison of offline boundary predictors."""

import importlib.metadata
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from skyjo.experiments import runs
from skyjo.learning import boundary_data, boundary_grid, boundary_value

REPOSITORY = Path(__file__).resolve().parents[3]
KINDS = ("logistic", "mlp", "grid", "monotonic_grid")


@dataclass(frozen=True)
class Settings:
    seeds: tuple = (0, 1, 2)
    train_iterations: tuple = (120, 130)
    validation_iterations: tuple = (131, 133)
    test_iterations: tuple = (134, 136)
    training_games: tuple = (512, 2048, 8192, 0)
    knots: tuple = (-50, 0, 25, 50, 75, 100)
    curvature_weights: tuple = (0.0, 0.001, 0.01, 0.1)
    max_updates: int = 5000
    validation_interval: int = 100
    batch_size: int = 256
    learn_rate: float = 0.003
    weight_decay: float = 0.0001
    hidden_width: int = 32
    bootstrap_samples: int = 20000
    bootstrap_seed: int = 20261020

    def __post_init__(self):
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Provide distinct seeds")
        if any(
            type(s) is not int or not 0 <= s < 2**32
            for s in (*self.seeds, self.bootstrap_seed)
        ):
            raise ValueError("Seeds must be uint32 integers")
        for name in (
            "max_updates",
            "validation_interval",
            "batch_size",
            "hidden_width",
            "bootstrap_samples",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not np.isfinite(self.learn_rate)
            or self.learn_rate <= 0
            or not np.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError("Invalid optimizer settings")
        if not self.curvature_weights or any(
            not np.isfinite(w) or w < 0 for w in self.curvature_weights
        ):
            raise ValueError("Curvature weights must be finite and nonnegative")
        if len(set(self.curvature_weights)) != len(self.curvature_weights):
            raise ValueError("Curvature weights must be distinct")
        boundary_grid.BoundaryGrid(
            np.asarray(self.knots), np.zeros((len(self.knots),) * 2), True
        )


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _manifest(dataset, indices):
    return {
        "row_indices": indices.tolist(),
        "game_ids": np.unique(dataset.game_ids[indices]).tolist(),
    }


def launch_grid_comparison(source_run, config, runs_dir, options, *, allow_dirty=False):
    settings = Settings(**options)
    dataset = boundary_data.load_boundaries(
        sorted((source_run / "metrics").glob("rounds-*.jsonl"))
    )
    if dataset.scores.shape[1] != 2:
        raise ValueError("The grid comparison requires two-player games")
    splits = boundary_data.chronological_split(
        dataset,
        {
            name: getattr(settings, f"{name}_iterations")
            for name in ("train", "validation", "test")
        },
    )
    subsets = boundary_data.nested_game_subsets(
        dataset, splits["train"], settings.training_games, settings.seeds
    )
    configuration = {
        "name": "boundary-grid-comparison",
        "source_run": str(source_run),
        "settings": asdict(settings),
        "execution": {"device": "cpu", "threads": 1},
        "scipy_version": importlib.metadata.version("scipy"),
        "selection": "Validation MSE only; mean seed metrics, not ensembles",
        "primary": "Full-data monotonic minus unconstrained grid and validation-selected existing baseline; paired 97.5% game intervals",
    }
    recorder = runs.RunRecorder.create(
        root=Path(runs_dir),
        repository=REPOSITORY,
        input_path=config,
        input_bytes=config.read_bytes(),
        configuration=configuration,
        entrypoint="run_boundary_value_experiment.py:experiment",
        invocation=[
            "--source-run",
            str(source_run),
            "--config",
            str(config),
            "--runs-dir",
            str(Path(runs_dir).resolve()),
            *(["--allow-dirty"] if allow_dirty else []),
        ],
        allow_dirty=allow_dirty,
    )
    threads = torch.get_num_threads()
    with recorder:
        try:
            torch.set_num_threads(1)
            _snapshot(recorder, dataset, splits, subsets)
            print(f"Grid comparison: {recorder.path}", flush=True)
            candidates, models = _fit_candidates(
                recorder, dataset, splits, subsets, settings
            )
            selection = select_candidates(candidates)
            write_json(recorder.path / "selection.json", selection)
            recorder.register_artifact(
                recorder.path / "selection.json",
                kind="frozen_validation_selection",
                progress={},
            )
            recorder.record_event("selection_frozen")
            # No test prediction or metric is computed before the selection artifact exists.
            report, predictions = _evaluate(
                dataset, splits, candidates, models, selection, settings
            )
            write_json(recorder.path / "results.json", report)
            test = splits["test"]
            np.savez_compressed(
                recorder.path / "predictions.npz",
                scores=dataset.scores[test],
                targets=dataset.targets[test],
                game_ids=dataset.game_ids[test],
                iterations=dataset.iterations[test],
                **predictions,
            )
            from skyjo.analytics.boundary_grid_report import write_report

            write_report(recorder.path, report, models, selection, model_predict)
            for path in sorted(recorder.path.iterdir()):
                if (
                    path.name in {"results.json", "predictions.npz", "report.md"}
                    or path.suffix == ".png"
                ):
                    recorder.register_artifact(
                        path, kind="comparison_result", progress={}
                    )
            # Sources are read-only; also detect an external modification during fitting.
            if any(
                runs.file_digest(Path(s["path"])) != s["sha256"]
                for s in dataset.sources
            ):
                raise ValueError("Source round logs changed during comparison")
            return recorder.path
        finally:
            torch.set_num_threads(threads)


def _snapshot(recorder, dataset, splits, subsets):
    root = recorder.path
    np.savez_compressed(
        root / "data/boundaries.npz",
        scores=dataset.scores,
        targets=dataset.targets,
        game_ids=dataset.game_ids,
        iterations=dataset.iterations,
        round_numbers=dataset.round_numbers,
    )
    write_json(root / "sources.json", dataset.sources)
    write_json(
        root / "split.json",
        {name: _manifest(dataset, indices) for name, indices in splits.items()},
    )
    write_json(
        root / "subsets.json",
        {
            f"n{count}-s{seed}": _manifest(dataset, indices)
            for (count, seed), indices in subsets.items()
        },
    )
    for name in ("data/boundaries.npz", "sources.json", "split.json", "subsets.json"):
        recorder.register_artifact(root / name, kind="experiment_data", progress={})
    sources = [
        *REPOSITORY.glob("src/**/*.py"),
        *REPOSITORY.glob("tests/test_boundary*.py"),
    ]
    sources += [
        REPOSITORY / name
        for name in ("run_boundary_value_experiment.py", "pyproject.toml", "uv.lock")
    ]
    for source in sources:
        destination = root / "source" / source.relative_to(REPOSITORY)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        recorder.register_artifact(destination, kind="source_snapshot", progress={})


def model_predict(model, scores):
    if isinstance(model, boundary_grid.BoundaryGrid):
        return model.predict(scores)
    return boundary_value.predict(model, scores)


def load_model(root, candidate):
    """Restore offline artifacts without expanding the production loader."""
    path = root / candidate["checkpoint"]
    if candidate["kind"] in ("grid", "monotonic_grid"):
        return boundary_grid.BoundaryGrid.load(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = boundary_value.BoundaryValueModel(
            saved["kind"], 2, saved["hidden_width"]
        )
    model.load_state_dict(saved["model_state_dict"])
    return model


def _fit_candidates(recorder, dataset, splits, subsets, settings):
    candidates, models, cache = [], {}, {}
    validation = splits["validation"]
    for (count, seed), train in sorted(subsets.items()):
        for kind in KINDS:
            weights = (
                settings.curvature_weights
                if kind in ("grid", "monotonic_grid")
                else (None,)
            )
            for weight in weights:
                identity = f"n{count}-{kind}-s{seed}" + (
                    f"-w{weight:g}" if weight is not None else ""
                )
                entry = {
                    "id": identity,
                    "kind": kind,
                    "training_games": count,
                    "training_boundaries": len(train),
                    "seed": seed,
                    "curvature_weight": weight,
                }
                cache_key = (kind, weight, train.tobytes())
                if weight is not None and cache_key in cache:
                    original = cache[cache_key]
                    entry.update(
                        {
                            key: original[key]
                            for key in (
                                "checkpoint",
                                "validation_mse",
                                "parameter_count",
                                "diagnostics",
                            )
                        }
                    )
                    entry["reused_from"] = original["id"]
                    model = models[original["id"]]
                else:
                    model, details, history = _fit_one(
                        dataset, train, validation, kind, seed, weight, settings
                    )
                    entry.update(details)
                    entry["validation_mse"] = float(
                        np.mean(
                            (
                                model_predict(model, dataset.scores[validation])
                                - dataset.targets[validation]
                            )
                            ** 2
                        )
                    )
                    suffix = "npz" if weight is not None else "pth"
                    entry["checkpoint"] = f"checkpoints/{identity}.{suffix}"
                    path = recorder.path / entry["checkpoint"]
                    if weight is not None:
                        model.save(path)
                    else:
                        torch.save(
                            {
                                "format": "skyjo.boundary-value",
                                "version": 1,
                                "kind": kind,
                                "players": 2,
                                "hidden_width": settings.hidden_width,
                                "score_scale": 100.0,
                                "input_order": "next starter first, then cyclic seat order",
                                "model_state_dict": model.state_dict(),
                                "seed": seed,
                                "best_step": entry["diagnostics"]["best_step"],
                            },
                            path,
                        )
                    recorder.register_artifact(
                        path, kind="offline_boundary_model", progress={}
                    )
                    restored = load_model(recorder.path, entry)
                    if not np.array_equal(
                        model_predict(model, dataset.scores[validation]),
                        model_predict(restored, dataset.scores[validation]),
                    ):
                        raise ValueError("Reloaded model predictions differ")
                    with (recorder.path / "curves.jsonl").open("a") as stream:
                        for row in history:
                            stream.write(
                                json.dumps({"id": identity, **row}, allow_nan=False)
                                + "\n"
                            )
                    if weight is not None:
                        cache[cache_key] = entry
                models[identity] = model
                candidates.append(entry)
                with (recorder.path / "candidates.jsonl").open("a") as stream:
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
                recorder.record_event(
                    "candidate_completed",
                    context={"id": identity},
                    metrics={"validation_mse": entry["validation_mse"]},
                )
                print(
                    f"{identity}: validation MSE={entry['validation_mse']:.6f}"
                    + (" (reused deterministic fit)" if "reused_from" in entry else ""),
                    flush=True,
                )
    for name in ("curves.jsonl", "candidates.jsonl"):
        recorder.register_artifact(
            recorder.path / name, kind="fitting_evidence", progress={}
        )
    return candidates, models


def _fit_one(dataset, train, validation, kind, seed, weight, settings):
    if weight is not None:
        fit = boundary_grid.fit_grid(
            dataset.scores[train],
            dataset.targets[train],
            knots=settings.knots,
            monotonic=kind == "monotonic_grid",
            curvature_weight=weight,
        )
        return (
            fit.model,
            {"parameter_count": fit.model.logits.size, "diagnostics": fit.diagnostics},
            [],
        )
    # Pass only train and validation rows into fitting, never test labels.
    fitting = np.concatenate((train, validation))
    fit = boundary_value.fit_model(
        dataset.scores[fitting],
        dataset.targets[fitting],
        np.arange(len(train)),
        np.arange(len(train), len(fitting)),
        kind=kind,
        seed=seed,
        max_updates=settings.max_updates,
        validation_interval=settings.validation_interval,
        batch_size=settings.batch_size,
        learn_rate=settings.learn_rate,
        weight_decay=settings.weight_decay,
        hidden_width=settings.hidden_width,
    )
    return (
        fit.model,
        {
            "parameter_count": sum(p.numel() for p in fit.model.parameters()),
            "diagnostics": {
                "best_step": fit.best_step,
                "optimizer_steps": fit.optimizer_steps,
                "training_seconds": fit.training_seconds,
                "still_improving_at_limit": fit.best_step == settings.max_updates,
            },
        },
        fit.history,
    )


def select_candidates(candidates):
    """Select from validation records only, with larger smoothing on exact ties."""
    selected, choices = [], []
    sizes = sorted({c["training_games"] for c in candidates})
    for count in sizes:
        for kind in KINDS:
            rows = [
                c
                for c in candidates
                if c["training_games"] == count and c["kind"] == kind
            ]
            weights = {c["curvature_weight"] for c in rows}
            weight = min(
                weights,
                key=lambda w: (
                    np.mean(
                        [
                            c["validation_mse"]
                            for c in rows
                            if c["curvature_weight"] == w
                        ]
                    ),
                    -(w or 0),
                ),
            )
            chosen = [c for c in rows if c["curvature_weight"] == weight]
            selected.extend(c["id"] for c in chosen)
            choices.append(
                {
                    "training_games": count,
                    "kind": kind,
                    "curvature_weight": weight,
                    "validation_mse": float(
                        np.mean([c["validation_mse"] for c in chosen])
                    ),
                }
            )
    baseline = min(
        (
            c
            for c in choices
            if c["training_games"] == sizes[-1] and c["kind"] in ("logistic", "mlp")
        ),
        key=lambda c: (c["validation_mse"], c["kind"]),
    )["kind"]
    return {
        "selected_ids": selected,
        "choices": choices,
        "primary_baseline": baseline,
        "full_training_games": sizes[-1],
    }


def paired_interval(differences, game_ids, *, samples, seed):
    """Whole-game resampling retains the boundary-weighted point estimate."""
    _, inverse = np.unique(game_ids, return_inverse=True)
    counts = np.bincount(inverse)
    totals = np.bincount(inverse, weights=differences)
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples)
    for index in range(samples):
        draw = rng.integers(len(counts), size=len(counts))
        estimates[index] = totals[draw].sum() / counts[draw].sum()
    return {
        "mean": float(np.mean(differences)),
        "ci97_5": np.quantile(estimates, [0.0125, 0.9875]).tolist(),
        "bootstrap_games": len(counts),
        "bootstrap_samples": samples,
    }


def _conditional_metrics(predictions, targets, scores, iterations):
    near = (scores >= 80).sum(axis=1)
    gap = np.abs(scores[:, 0] - scores[:, 1])
    masks = {
        "both_near_100": near == 2,
        "one_near_100": near == 1,
        "neither_near_100": near == 0,
        "gap_below_10": gap < 10,
        "gap_10_to_30": (gap >= 10) & (gap < 30),
        "gap_at_least_30": gap >= 30,
        "negative_scores": (scores < 0).any(axis=1),
    }
    masks.update(
        {
            f"iteration_{iteration}": iterations == iteration
            for iteration in np.unique(iterations)
        }
    )
    return {
        name: boundary_value.probability_metrics(
            predictions[mask], targets[mask], scores[mask]
        )
        for name, mask in masks.items()
    }


def _evaluate(dataset, splits, candidates, models, selection, settings):
    test = splits["test"]
    scores, targets, iterations = (
        dataset.scores[test],
        dataset.targets[test],
        dataset.iterations[test],
    )
    results, predictions = [], {}
    for entry in candidates:
        if entry["id"] not in selection["selected_ids"]:
            continue
        prediction = model_predict(models[entry["id"]], scores)
        predictions[entry["id"]] = prediction
        results.append(
            {
                **entry,
                "metrics": boundary_value.probability_metrics(
                    prediction, targets, scores
                ),
                "conditional": _conditional_metrics(
                    prediction, targets, scores, iterations
                ),
            }
        )
    averages = []
    for count in sorted({r["training_games"] for r in results}):
        for kind in KINDS:
            rows = [
                r for r in results if r["training_games"] == count and r["kind"] == kind
            ]
            averages.append(
                {
                    "training_games": count,
                    "kind": kind,
                    **{
                        metric: float(np.mean([r["metrics"][metric] for r in rows]))
                        for metric in (
                            "value_mse",
                            "brier_score",
                            "cross_entropy",
                            "ece",
                        )
                    },
                }
            )
    full = selection["full_training_games"]
    errors = {}
    for kind in KINDS:
        errors[kind] = np.mean(
            [
                np.mean((predictions[r["id"]] - targets) ** 2, axis=1)
                for r in results
                if r["kind"] == kind and r["training_games"] == full
            ],
            axis=0,
        )
    comparisons = {
        f"monotonic_minus_{kind}": paired_interval(
            errors["monotonic_grid"] - errors[kind],
            dataset.game_ids[test],
            samples=settings.bootstrap_samples,
            seed=settings.bootstrap_seed,
        )
        for kind in ("grid", selection["primary_baseline"])
    }
    outside = ((scores < settings.knots[0]) | (scores > settings.knots[-1])).any(axis=1)
    report = {
        "dataset": dataset.summary,
        "splits": {
            name: {
                "games": len(np.unique(dataset.game_ids[indices])),
                "boundaries": len(indices),
            }
            for name, indices in splits.items()
        },
        "selection": selection,
        "models": results,
        "test_averages": averages,
        "primary_comparisons": comparisons,
        "uniform": boundary_value.probability_metrics(
            np.full_like(targets, 0.5), targets, scores
        ),
        "clamped_test_rows": int(outside.sum()),
        "clamped_test_fraction": float(outside.mean()),
        "clamped_test_metrics": {
            r["id"]: boundary_value.probability_metrics(
                predictions[r["id"]][outside], targets[outside], scores[outside]
            )
            for r in results
        },
        "limits": "Boundary-weighted metrics; seed-mean errors, not ensembles. Intervals condition on fitted models and this test cohort, not training-seed uncertainty. Full-data grids reuse one deterministic fit. Learning curves are descriptive, validation budget fixed. No playing-strength or board-network learning claim.",
    }
    return report, predictions
