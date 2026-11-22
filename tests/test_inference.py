from pathlib import Path

import numpy as np
import pytest
import torch
from skyjo.experiments.contestants import load_model
from skyjo.learning import skynet
from skyjo.learning.batches import states_to_batch
from test_search import positions

from poc.inference import Inference


@pytest.mark.parametrize("checkpoint", ["checkpoint.pth", "rich-checkpoint.pth"])
def test_specialized_and_traced_predictions_preserve_checkpoint_outputs(checkpoint):
    torch.set_num_threads(1)
    model = load_model(Path(__file__).resolve().parents[1] / "inputs" / checkpoint)
    b = states_to_batch(positions())
    arrays = (b.spatial_inputs, b.non_spatial_inputs, b.action_masks)
    reference = Inference(model)
    for fast in (
        Inference(model, backend="traced"),
        Inference(model, backend="native"),
    ):
        for batch in (1, 7, 24):
            data = tuple(x[:batch] for x in arrays)
            expected = reference(*data)
            actual = fast(*data)
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)


def test_specialization_rejects_changed_layer_semantics():
    model = load_model(
        Path(__file__).resolve().parents[1] / "inputs/rich-checkpoint.pth"
    )
    model.card_within_column_attention[0].norm1.eps = 0.1
    with pytest.raises(ValueError, match="norm1"):
        Inference(model, backend="native")


def test_specialization_respects_the_supplied_action_mask():
    model = load_model(
        Path(__file__).resolve().parents[1] / "inputs/rich-checkpoint.pth"
    )
    batch = states_to_batch(positions())
    masks = batch.action_masks.copy()
    for mask in masks:
        legal = np.flatnonzero(mask)
        if len(legal) > 1:
            mask[legal[0]] = 0
    data = batch.spatial_inputs, batch.non_spatial_inputs, masks
    expected = Inference(model)(*data)
    actual = Inference(model, backend="native")(*data)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize(
    "model_type",
    [
        skynet.EquivariantSkyNet,
        skynet.RichEquivariantSkyNet,
        skynet.RichBoardEquivariantSkyNet,
    ],
)
@pytest.mark.parametrize("normalization", ["actions", "groups"])
def test_exported_families_and_policy_normalization(model_type, normalization):
    model = model_type(
        (2, 3, 4, 17),
        (69,),
        (2,),
        (28,),
        torch.device("cpu"),
        embedding_dimensions=8,
        global_state_embedding_dimensions=16,
        num_heads=4,
        policy_normalization=normalization,
        auxiliary_objectives={"round_raw_score": 1.0},
    )
    rng_before = torch.random.get_rng_state().clone()
    fast = Inference(model, backend="native")
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before, rtol=0, atol=0)
    b = states_to_batch(positions())
    data = b.spatial_inputs, b.non_spatial_inputs, b.action_masks
    expected = Inference(model)(*data)
    actual = fast(*data)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)
    assert fast.verification["positions"] == 24


def test_torch_backend_accepts_a_model_experiment_that_native_rejects():
    model = load_model(
        Path(__file__).resolve().parents[1] / "inputs/rich-checkpoint.pth"
    )
    model.card_within_column_attention[0].mlp[1] = torch.nn.GELU()
    with pytest.raises(ValueError, match="mlp.1"):
        Inference(model, backend="native")
    b = states_to_batch(positions())
    values, policies = Inference(model, backend="torch")(
        b.spatial_inputs, b.non_spatial_inputs, b.action_masks
    )
    np.testing.assert_allclose(values.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(policies.sum(-1), 1, atol=1e-6)


def test_export_rejects_malformed_weights_before_native_evaluation():
    model = load_model(
        Path(__file__).resolve().parents[1] / "inputs/rich-checkpoint.pth"
    )
    model.value_tail.mlp[0].bias = torch.nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="value_tail.mlp.0.bias"):
        Inference(model, backend="native")


def test_first_real_batch_catches_unexpected_runtime_computation(monkeypatch):
    model = load_model(
        Path(__file__).resolve().parents[1] / "inputs/rich-checkpoint.pth"
    )
    forward = type(model).forward

    def modified_forward(self, *args):
        output = forward(self, *args)
        return skynet.ModelOutput(output.value.flip(-1), output.policy_logits)

    monkeypatch.setattr(type(model), "forward", modified_forward)
    inference = Inference(model, backend="native")
    b = states_to_batch(positions())
    with pytest.raises(ValueError, match="verification failed"):
        inference(b.spatial_inputs, b.non_spatial_inputs, b.action_masks)


@pytest.mark.parametrize("invalid", ["flattened", "soft_cards", "empty_mask"])
def test_native_inference_rejects_observations_outside_its_contract(invalid):
    model = load_model(Path(__file__).resolve().parents[1] / "inputs/checkpoint.pth")
    evaluator = Inference(model, backend="native").native
    batch = states_to_batch(positions())
    spatial, nonspatial, mask = (
        batch.spatial_inputs,
        batch.non_spatial_inputs,
        batch.action_masks,
    )
    if invalid == "flattened":
        spatial = spatial.reshape(len(spatial), -1)
    elif invalid == "soft_cards":
        spatial[0, 0, 0, 0] = 1 / 17
    else:
        mask[0] = 0
    with pytest.raises(ValueError):
        evaluator.evaluate(spatial, nonspatial, mask)
