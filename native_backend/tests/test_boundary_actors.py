"""A frozen head follows its board's worker or seat through normal actor setup."""

import sys
from dataclasses import replace

import numpy as np
import pytest
import torch
from poc import evaluation, matches

from skyjo.experiments import contestants, continuous_generation, runs
from skyjo.experiments.evaluation import EvaluationConfig
from skyjo.learning import checkpoint
from skyjo.learning.boundary_value import BoundaryValueModel


@pytest.fixture
def heads(tmp_path, rich_checkpoint):
    def constant_head(logits):
        model = BoundaryValueModel("logistic", 2)
        with torch.no_grad():
            model.network.weight.zero_()
            model.network.bias.copy_(torch.tensor(logits))
        return {
            "format": "skyjo.boundary-value",
            "version": 1,
            "kind": "logistic",
            "players": 2,
            "hidden_width": model.hidden_width,
            "score_scale": 100.0,
            "input_order": "next starter first, then cyclic seat order",
            "model_state_dict": model.state_dict(),
        }

    bundle, standalone = tmp_path / "bundle.pth", tmp_path / "head.pth"
    torch.save(
        {
            **checkpoint.decode_checkpoint(rich_checkpoint),
            "boundary_value": constant_head([0.0, np.log(3)]),
        },
        bundle,
    )
    torch.save(constant_head([np.log(3), 0.0]), standalone)
    return bundle, standalone


class ActorReady(Exception):
    """End the setup probe before playing a game."""


@pytest.mark.parametrize("backend", ["native", "python"])
@pytest.mark.parametrize("override", [True, False])
def test_continuous_actor_uses_selected_frozen_head(
    tmp_path, heads, monkeypatch, backend, override
):
    from poc import training

    # The native test suite imports the extension as poc._native; share that
    # worker module with the application entry point to avoid two pybind loads.
    monkeypatch.setitem(sys.modules, "native_backend.poc.training", training)

    bundle, standalone = heads
    bank = tmp_path / "bank"
    (bank / "actors").mkdir(parents=True)
    actor_digest = continuous_generation._pin_input(bank, bundle, None)
    cfg = {
        "players": 2,
        "backend": backend,
        "search": {"iterations": 4},
        "seed": 11,
        "generation": {
            "concurrent_games": 1,
            "start_state": "standard",
            "fast_search_iterations": 0,
            "full_search_probability": 1.0,
        },
    }
    if override:
        cfg["boundary_sha256"] = continuous_generation._pin_input(
            bank, standalone, None
        )
    expected = [0.75, 0.25] if override else [0.25, 0.75]

    def native_probe(inference, **kwargs):
        np.testing.assert_allclose(inference.boundary(20, 18, 0), expected)
        np.testing.assert_allclose(inference.boundary(18, 20, 1), expected[::-1])
        raise ActorReady

    prepare = contestants.prepare

    def python_probe(*args, **kwargs):
        from skyjo.learning.boundary_inference import fixed_seat_values

        model = prepare(*args, **kwargs).boundary_evaluator.model
        np.testing.assert_allclose(
            fixed_seat_values(model, [[20, 18], [18, 20]], [0, 1]),
            [expected, expected[::-1]],
        )
        raise ActorReady

    monkeypatch.setattr(training, "generate", native_probe)
    monkeypatch.setattr(contestants, "prepare", python_probe)
    with pytest.raises(ActorReady):
        continuous_generation._produce(
            bank, {"start": 0, "count": 1, "checkpoint_sha256": actor_digest}, cfg
        )


def test_native_faceoff_routes_role_head_and_settlement_budget_across_seats(
    rich_checkpoint, heads, monkeypatch
):
    bundle, standalone = heads
    control = contestants.ContestantConfig(
        checkpoint=str(rich_checkpoint), iterations=2
    )
    variant = replace(
        control,
        checkpoint=str(bundle),
        boundary_checkpoint=str(standalone),
        search=replace(control.search, settlement_samples_per_visit=10),
    )
    cfg = EvaluationConfig(
        control=control, variant=variant, seed_count=1, workers=1, threads=1
    )
    starts = []

    class BatchProbe:
        def set(self, slot, state, rng, boundary, samples):
            starts.append(
                (slot, samples, None if boundary is None else boundary(20, 18, 0))
            )

        def advance(self):
            raise ActorReady

    monkeypatch.setattr(matches, "make_batch", lambda *_: BatchProbe())
    with pytest.raises(ActorReady):
        evaluation.evaluate_checkpoints(cfg, inference_backend="torch")
    assert starts[0] == (0, 1, None)
    assert starts[1][:2] == (1, 10)
    np.testing.assert_allclose(starts[1][2], [0.75, 0.25])
    monkeypatch.setattr(evaluation, "worker", lambda _: [])
    result = evaluation.evaluate_checkpoints(cfg, inference_backend="torch")
    assert result.boundary_checkpoints == {
        "control": None,
        "variant": {"path": str(standalone), "sha256": runs.file_digest(standalone)},
    }
