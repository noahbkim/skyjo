"""Frozen, game-weighted monitoring panels; never a source of learner batches."""

from pathlib import Path

import numpy as np
import torch

from skyjo.learning import batches, observations

from . import runs, search_positions

FIELDS = ("spatial_inputs", "non_spatial_inputs", "action_masks")


def load_panels(config):
    """Validate explicit inputs before training and pin exactly the arrays used."""
    sources, panels = {}, {}
    positions = []
    if config.tactical:
        folder = (
            Path(config.tactical_directory)
            if config.tactical_directory
            else Path(__file__).resolve().parents[3] / "data/search-positions"
        )
        positions = search_positions.load_suite(folder)
        sources["tactical"] = {
            str(p.resolve()): runs.file_digest(p) for p in sorted(folder.glob("*.json"))
        }
    for name, location in [
        ("ordinary", config.ordinary_panel),
        ("fixed_score", config.fixed_score_panel),
    ]:
        if location is None:
            continue
        folder = Path(location)
        required = (
            *FIELDS,
            "game_id",
            "value" if name == "ordinary" else "target_points",
        )
        optional = ("round_raw_score", "round_doubled") if name == "ordinary" else ()
        paths = {field: folder / f"{field}.npy" for field in required}
        paths.update(
            {
                field: folder / f"{field}.npy"
                for field in optional
                if (folder / f"{field}.npy").exists()
            }
        )
        arrays = {
            field: np.load(path, allow_pickle=False) for field, path in paths.items()
        }
        size = len(arrays["game_id"])
        shapes = (
            observations.spatial_input_shape(2),
            observations.get_non_spatial_input_shape(2),
            observations.action_mask_shape(),
        )
        for field, shape in zip(FIELDS, shapes, strict=True):
            if arrays[field].shape != (size, *shape):
                raise ValueError(f"{name} panel has incompatible {field} shape")
        if not size or arrays["game_id"].shape != (size,):
            raise ValueError(
                f"{name} panel needs nonempty per-position game identities"
            )
        for field, array in arrays.items():
            if field != "game_id" and not np.isfinite(array).all():
                raise ValueError(f"{name} panel has nonfinite {field}")
        if not np.all(arrays["action_masks"].sum(axis=1) > 0):
            raise ValueError("Monitoring positions need legal actions")
        for field in ("value", "round_raw_score", "round_doubled"):
            if field in arrays and arrays[field].shape != (size, 2):
                raise ValueError(f"{name} panel has incompatible {field} targets")
        if name == "ordinary":
            value = arrays["value"]
            if np.any(value < 0) or not np.allclose(value.sum(axis=1), 1, atol=1e-5):
                raise ValueError("Invalid monitoring win-credit targets")
        elif arrays["target_points"].shape != (size,):
            raise ValueError(
                "Fixed-score panel targets must be opponent points per row"
            )
        for array in arrays.values():
            array.flags.writeable = False
        panels[name] = arrays
        sources[name] = {str(p.resolve()): runs.file_digest(p) for p in paths.values()}
    return positions, panels, sources


def game_weights(ids):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return 1.0 / (counts[inverse] * len(counts))


def prediction_metrics(predictions, data, *, fixed_score=False):
    """Inputs and outputs use current-player ordering; fixed labels refer to seat 1."""
    weights = game_weights(data["game_id"])
    metrics = {"positions": len(weights), "games": len(np.unique(data["game_id"]))}
    absent = {}
    if fixed_score:
        if "round_raw_score" not in predictions:
            return {
                **metrics,
                "not_applicable": {"fixed_score": "model has no round_raw_score head"},
            }
        error = predictions["round_raw_score"][:, 1] * 144 - data["target_points"]
        metrics.update(
            mae_points=float(weights @ np.abs(error)),
            rmse_points=float(np.sqrt(weights @ error**2)),
            bias_points=float(weights @ error),
        )
        return metrics
    value, target = predictions["value"], data["value"]
    metrics.update(
        value_brier=float(weights @ ((value - target) ** 2).mean(axis=1)),
        value_log_loss=float(
            weights @ -(target * np.log(np.clip(value, 1e-7, 1))).sum(axis=1)
        ),
    )
    bins = np.minimum((value[:, 0] * 10).astype(int), 9)
    calibration = []
    for index in range(10):
        selected = bins == index
        if selected.any():
            w = weights[selected]
            calibration.append(
                {
                    "bin": index,
                    "positions": int(selected.sum()),
                    "weight": float(w.sum()),
                    "predicted": float(w @ value[selected, 0] / w.sum()),
                    "observed": float(w @ target[selected, 0] / w.sum()),
                }
            )
    for name in ("round_raw_score", "round_doubled"):
        if name not in predictions or name not in data:
            absent[name] = "head or panel labels unavailable"
            continue
        p, z = predictions[name], data[name]
        if name == "round_raw_score":
            metrics["raw_score_mae_points"] = float(
                weights @ (np.abs(p - z) * 144).mean(axis=1)
            )
        else:
            metrics["doubling_bce"] = float(
                weights @ (np.logaddexp(0, p) - p * z).mean(axis=1)
            )
    return {**metrics, "calibration": calibration, "not_applicable": absent}


@torch.inference_mode()
def evaluate_panels(model, panels):
    results = {}
    for name, data in panels.items():
        pieces = {}
        for start in range(0, len(data["game_id"]), 256):
            batch = batches.TrainingBatch(
                *(data[field][start : start + 256] for field in FIELDS)
            )
            tensors = batches.to_tensors(batch, device=model.device)
            output = model(
                tensors.spatial_inputs, tensors.non_spatial_inputs, tensors.action_masks
            )
            for key, values in {
                "value": output.value,
                **output.auxiliary_outputs,
            }.items():
                array = values.cpu().numpy()
                if not np.isfinite(array).all():
                    raise ValueError(f"Nonfinite monitoring output: {key}")
                pieces.setdefault(key, []).append(array)
        predictions = {key: np.concatenate(parts) for key, parts in pieces.items()}
        value = predictions["value"]
        if np.any(value < 0) or not np.allclose(value.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Invalid monitoring value probabilities")
        results[name] = prediction_metrics(
            predictions, data, fixed_score=name == "fixed_score"
        )
    return {
        "panels": results,
        "interpretation": "Fixed monitoring panels, not untouched final tests. Ordinary outcomes belong to the generating policy; fixed-score labels are exact opponent scores. All metrics weight games equally.",
    }
