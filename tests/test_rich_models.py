"""Named rich models must work through native training and checkpoint readers."""

import random

import numpy as np
import pytest
import torch

from skyjo.engine import game
from skyjo.experiments import experiment_config, training_setup
from skyjo.experiments.contestants import load_model
from skyjo.experiments.settings import SelfPlayRunConfig
from skyjo.learning import batches, buffer, checkpoint, models, skynet
from skyjo.learning.learner import Learner

OBJECTIVES = {"round_raw_score": 0.1, "round_doubled": 0.1}


def training_batch():
    states = []
    for seed in (7, 11):
        rng = random.Random(seed)
        state = game.start_round(game.new(players=2, top=game.CARD_0), rng=rng)
        for _ in range(2):
            state = game.apply_action(state, game.MASK_FLIP_SECOND_RIGHT, rng=rng)
        states.append(game.apply_action(state, game.MASK_DRAW, rng=rng))
    inputs = batches.states_to_batch(states)
    return batches.TrainingBatch(
        inputs.spatial_inputs,
        inputs.non_spatial_inputs,
        inputs.action_masks,
        {
            "value": np.array([[1, 0], [0, 1]], dtype=np.float32),
            "policy": inputs.action_masks / inputs.action_masks.sum(-1, keepdims=True),
            "round_raw_score": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
            "round_doubled": np.array([[0, 1], [1, 0]], dtype=np.float32),
        },
    )


@pytest.mark.parametrize(
    "name,parameters",
    [
        (skynet.RICH_EQUIVARIANT_ARCHITECTURE_NAME, 82748),
        (skynet.RICH_BOARD_EQUIVARIANT_ARCHITECTURE_NAME, 99484),
    ],
)
@pytest.mark.parametrize("value_initialization", ["random", "neutral"])
def test_named_online_model_starts_fresh_and_resumes_exactly(
    tmp_path, name, parameters, value_initialization
):
    config = experiment_config.resolve_configuration(
        {
            "seed": 17,
            "model": {"name": name, "value_initialization": value_initialization},
            "auxiliary_objectives": OBJECTIVES,
            "replay": {"capacity": 8},
        },
        base_directory=tmp_path,
    )
    settings = SelfPlayRunConfig.from_resolved(config)
    session = training_setup.prepare_training(
        settings, tmp_path / "checkpoints", parent=None, run_id="rich-test"
    )
    learner = session.learner
    assert learner.model.architecture_name == name
    assert learner.model.policy_normalization == "groups"
    assert sum(p.numel() for p in learner.model.parameters()) == parameters
    assert not learner.optimizer.state and len(session.replay) == 0
    assert session.state.progress == checkpoint.TrainingProgress()
    batch = training_batch()
    session.replay.append(batch, buffer.GameProvenance(0))
    learner.fit(session.replay, steps=1, batch_size=2)
    path = checkpoint.save_checkpoint(
        tmp_path / "trained.pth",
        model=learner.model,
        optimizer=learner.optimizer,
        configuration=session.checkpoint_configuration,
        progress=checkpoint.TrainingProgress(optimizer_steps=1),
        sampling_rng=learner.sampling_rng,
    )
    restored = load_model(path)
    tensors = batches.to_tensors(batch, device="cpu")
    inputs = (tensors.spatial_inputs, tensors.non_spatial_inputs, tensors.action_masks)
    learner.model.eval()
    with torch.inference_mode():
        original, reloaded = learner.model(*inputs), restored(*inputs)
    for old, new in (
        (original.value, reloaded.value),
        (original.policy_logits, reloaded.policy_logits),
        *[
            (original.auxiliary_outputs[k], reloaded.auxiliary_outputs[k])
            for k in OBJECTIVES
        ],
    ):
        assert torch.isfinite(new).all()
        torch.testing.assert_close(old, new, atol=0, rtol=0)
    assert not reloaded.policy_logits.softmax(-1)[~tensors.action_masks.bool()].any()
    resumed = Learner.from_configuration(config, seed=99)
    checkpoint.restore_checkpoint(
        checkpoint.decode_checkpoint(path),
        model=resumed.model,
        optimizer=resumed.optimizer,
        sampling_rng=resumed.sampling_rng,
    )
    learner.fit(session.replay, steps=1, batch_size=2)
    resumed.fit(session.replay, steps=1, batch_size=2)
    for key, expected in learner.model.state_dict().items():
        torch.testing.assert_close(
            resumed.model.state_dict()[key], expected, atol=0, rtol=0
        )


@pytest.mark.parametrize(
    "name",
    [
        skynet.EQUIVARIANT_ARCHITECTURE_NAME,
        skynet.RICH_EQUIVARIANT_ARCHITECTURE_NAME,
        skynet.RICH_BOARD_EQUIVARIANT_ARCHITECTURE_NAME,
    ],
)
@pytest.mark.parametrize("players", [2, 3])
def test_neutral_value_initialization_preserves_other_weights_outputs_and_rng(
    name, players
):
    kwargs = {"players": players, "device": "cpu", "auxiliary_objectives": OBJECTIVES}
    torch.manual_seed(73)
    ordinary = models.build({"name": name}, **kwargs)
    ordinary_rng = torch.get_rng_state()
    torch.manual_seed(73)
    neutral = models.build({"name": name, "value_initialization": "neutral"}, **kwargs)
    assert torch.equal(torch.get_rng_state(), ordinary_rng)
    for key, expected in ordinary.state_dict().items():
        actual = neutral.state_dict()[key]
        if key.startswith("value_tail."):
            assert not actual.any()
        else:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    batch = batches.states_to_batch([game.new(players=players, top=game.CARD_0)])
    inputs = tuple(
        torch.from_numpy(x)
        for x in (batch.spatial_inputs, batch.non_spatial_inputs, batch.action_masks)
    )
    ordinary.eval()
    neutral.eval()
    before, output = ordinary(*inputs), neutral(*inputs)
    torch.testing.assert_close(
        output.value, torch.full_like(output.value, 1 / players), atol=0, rtol=0
    )
    torch.testing.assert_close(
        output.policy_logits, before.policy_logits, atol=0, rtol=0
    )
    for key in OBJECTIVES:
        torch.testing.assert_close(
            output.auxiliary_outputs[key], before.auxiliary_outputs[key], atol=0, rtol=0
        )
    # Neutral logits must be trainable, not a permanent override in forward().
    optimizer = torch.optim.SGD(neutral.parameters(), lr=0.01)
    (-output.value[:, 0].log().mean()).backward()
    optimizer.step()
    assert neutral(*inputs).value[0, 0] > 1 / players


def test_board_refinement_trains_through_value_and_policy_paths():
    torch.manual_seed(5)
    model = models.build(
        {"name": skynet.RICH_BOARD_EQUIVARIANT_ARCHITECTURE_NAME},
        players=2,
        device="cpu",
    )
    tensors = batches.to_tensors(training_batch(), device="cpu")
    output = model(
        tensors.spatial_inputs, tensors.non_spatial_inputs, tensors.action_masks
    )
    parameters = tuple(model.board_refinement.parameters())
    for objective in (
        output.value[:, 0].sum(),
        output.policy_logits[tensors.action_masks.bool()].square().sum(),
    ):
        gradients = torch.autograd.grad(objective, parameters, retain_graph=True)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        assert sum(gradient.abs().sum() for gradient in gradients) > 0
