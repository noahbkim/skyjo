"""Chronological isolation and one small recorded comparison."""

import json

import numpy as np
import pytest

from run_boundary_value_experiment import experiment
from skyjo.experiments.boundary_grid_experiment import (
    load_model,
    model_predict,
    paired_interval,
)
from skyjo.learning.boundary_data import (
    chronological_split,
    load_boundaries,
    nested_game_subsets,
)


def write_source(path, *, reverse_test=False):
    records = []
    for game in range(24):
        iteration = 1 if game < 12 else 2 if game < 18 else 3
        before = [game - 5, 40 - game]
        win = game % 2 == 0
        if reverse_test and iteration == 3:
            win = not win
        final = [100, 120] if win else [120, 100]
        if game % 5 == 0:
            final = [110, 110]
        for number, cumulative in enumerate((before, final), start=1):
            records.append(
                {
                    "run_id": "fixture",
                    "iteration": iteration,
                    "game_index": game,
                    "play_seed": game,
                    "round_number": number,
                    "partial_start": False,
                    "ending_player": game % 2,
                    "cumulative_scores": cumulative,
                    "scores": cumulative
                    if number == 1
                    else [a - b for a, b in zip(final, before, strict=True)],
                }
            )
    path.write_text("".join(json.dumps(row) + "\n" for row in records))


def test_chronological_split_and_paired_nested_subsets(tmp_path):
    source = tmp_path / "rounds.jsonl"
    write_source(source)
    dataset = load_boundaries([source])
    ranges = {"train": (1, 1), "validation": (2, 2), "test": (3, 3)}
    splits = chronological_split(dataset, ranges)
    assert [len(splits[k]) for k in ranges] == [12, 6, 6]
    groups = [set(dataset.game_ids[indices]) for indices in splits.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    subsets = nested_game_subsets(dataset, splits["train"], [4, 8, 0], [0, 1])
    repeated = nested_game_subsets(dataset, splits["train"], [4, 8, 0], [0, 1])
    for seed in (0, 1):
        assert set(subsets[4, seed]) < set(subsets[8, seed]) < set(subsets[12, seed])
        np.testing.assert_array_equal(subsets[4, seed], repeated[4, seed])
    with pytest.raises(ValueError, match="chronological"):
        chronological_split(dataset, {**ranges, "validation": (1, 2)})


def test_recorded_grid_comparison_and_test_labels_cannot_change_selection(tmp_path):
    source = tmp_path / "source"
    (source / "metrics").mkdir(parents=True)
    log = source / "metrics/rounds-000001.jsonl"
    write_source(log)
    config = tmp_path / "comparison.toml"
    config.write_text("""comparison = "grid"
seeds = [0, 1]
train_iterations = [1, 1]
validation_iterations = [2, 2]
test_iterations = [3, 3]
training_games = [4, 0]
knots = [-50, 0, 50, 100]
curvature_weights = [0.01, 0.1]
max_updates = 3
validation_interval = 1
batch_size = 4
bootstrap_samples = 20
""")
    original = log.read_bytes()
    root = experiment(source, config, tmp_path / "runs", allow_dirty=True)
    assert log.read_bytes() == original
    assert json.loads((root / "run.json").read_text())["status"] == "completed"
    report = json.loads((root / "results.json").read_text())
    predictions = np.load(root / "predictions.npz", allow_pickle=False)
    for entry in report["models"]:
        np.testing.assert_array_equal(
            model_predict(load_model(root, entry), predictions["scores"]),
            predictions[entry["id"]],
        )
    full_grid = [
        r
        for r in report["models"]
        if r["kind"] == "monotonic_grid" and r["training_games"] == 12
    ]
    assert full_grid[0]["checkpoint"] == full_grid[1]["checkpoint"]
    for name in (
        "selection.json",
        "subsets.json",
        "sources.json",
        "curves.jsonl",
        "report.md",
        "learning-curves.png",
        "probability-surfaces.png",
        "calibration.png",
    ):
        assert (root / name).is_file()
    write_source(log, reverse_test=True)
    second = experiment(source, config, tmp_path / "runs", allow_dirty=True)
    assert (root / "selection.json").read_bytes() == (
        second / "selection.json"
    ).read_bytes()
    changed = np.load(second / "predictions.npz", allow_pickle=False)
    assert not np.array_equal(predictions["targets"], changed["targets"])
    for entry in report["models"]:
        np.testing.assert_array_equal(predictions[entry["id"]], changed[entry["id"]])


def test_paired_interval_preserves_game_clusters_and_boundary_weighting():
    result = paired_interval(
        np.array([1.0, 1.0, 1.0, -1.0]),
        np.array(["a", "a", "a", "b"]),
        samples=200,
        seed=0,
    )
    assert result["mean"] == pytest.approx(0.5)
    assert result["ci97_5"] == [-1.0, 1.0]
    assert result["bootstrap_games"] == 2
