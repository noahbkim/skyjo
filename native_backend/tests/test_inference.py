from pathlib import Path

import numpy as np
import pytest
import torch
from native_helpers import positions

from native_backend.poc.inference import Inference
from skyjo.experiments.contestants import load_model
from skyjo.learning import skynet
from skyjo.learning.batches import states_to_batch


@pytest.fixture
def rich_model(rich_checkpoint):
    return load_model(rich_checkpoint)


@pytest.mark.parametrize("rich", [False, True], ids=["historical", "rich-board"])
def test_native_predictions_match_torch_across_batch_sizes(rich, rich_checkpoint):
    torch.set_num_threads(1)
    path = (
        rich_checkpoint
        if rich
        else Path(__file__).resolve().parents[1] / "inputs/checkpoint.pth"
    )
    model = load_model(path)
    b = states_to_batch(positions())
    arrays = (b.spatial_inputs, b.non_spatial_inputs, b.action_masks)
    reference = Inference(model)
    native = Inference(model, backend="native")
    for batch_size in (1, 7, 24):
        data = tuple(x[:batch_size] for x in arrays)
        for expected, actual in zip(reference(*data), native(*data), strict=True):
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)


def test_specialization_rejects_changed_layer_semantics(rich_model):
    rich_model.card_within_column_attention[0].norm1.eps = 0.1
    with pytest.raises(ValueError, match="norm1"):
        Inference(rich_model, backend="native")


def test_specialization_respects_the_supplied_action_mask(rich_model):
    batch = states_to_batch(positions())
    masks = batch.action_masks.copy()
    for mask in masks:
        legal = np.flatnonzero(mask)
        if len(legal) > 1:
            mask[legal[0]] = 0
    data = batch.spatial_inputs, batch.non_spatial_inputs, masks
    expected = Inference(rich_model)(*data)
    actual = Inference(rich_model, backend="native")(*data)
    for a, b in zip(expected, actual, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)


def test_legal_output_pruning_preserves_masked_policy_and_value(rich_model):
    batch = states_to_batch(positions())
    masks = batch.action_masks.copy()
    for mask in masks:
        # Exercise non-contiguous card slots, including across column boundaries.
        mask[np.flatnonzero(mask)[1::2]] = 0
    model = Inference(rich_model, backend="native").native
    card_actions = masks[:, 4:].any(axis=1)
    assert card_actions.any() and not card_actions.all()
    for selection in (~card_actions, card_actions, slice(None)):
        inputs = (
            batch.spatial_inputs[selection],
            batch.non_spatial_inputs[selection],
            masks[selection],
        )
        expected = model.evaluate(*inputs)
        actual = model.evaluate(*inputs, legal_outputs_only=True)
        for dense, pruned in zip(expected, actual, strict=True):
            np.testing.assert_allclose(pruned, dense, atol=2e-6, rtol=2e-5)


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


def test_torch_backend_accepts_a_model_experiment_that_native_rejects(rich_model):
    rich_model.card_within_column_attention[0].mlp[1] = torch.nn.GELU()
    with pytest.raises(ValueError, match="mlp.1"):
        Inference(rich_model, backend="native")
    b = states_to_batch(positions())
    values, policies = Inference(rich_model, backend="torch")(
        b.spatial_inputs, b.non_spatial_inputs, b.action_masks
    )
    np.testing.assert_allclose(values.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(policies.sum(-1), 1, atol=1e-6)


def test_export_rejects_malformed_weights_before_native_evaluation(rich_model):
    rich_model.value_tail.mlp[0].bias = torch.nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="value_tail.mlp.0.bias"):
        Inference(rich_model, backend="native")


def test_first_real_batch_catches_unexpected_runtime_computation(
    monkeypatch, rich_model
):
    forward = type(rich_model).forward

    def modified_forward(self, *args):
        output = forward(self, *args)
        return skynet.ModelOutput(output.value.flip(-1), output.policy_logits)

    monkeypatch.setattr(type(rich_model), "forward", modified_forward)
    inference = Inference(rich_model, backend="native")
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
