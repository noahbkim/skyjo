"""Online scheduling is explicit, observable, and separate from ordinary fits."""

import numpy as np
import pytest

from skyjo.engine import game
from skyjo.experiments import experiment_config, experiment_training, training_setup
from skyjo.experiments.settings import SelfPlayRunConfig
from skyjo.learning import batches, buffer, train


def test_online_configuration_applies_and_records_fit_decay(tmp_path):
    config = experiment_config.resolve_configuration(
        {
            "model": {
                "embedding_dimensions": 4,
                "global_state_embedding_dimensions": 8,
                "num_heads": 1,
                "value_initialization": "neutral",
            },
            "training": {
                "batch_size": 2,
                "replay_ratio": 3,
                "learn_rate": 0.001,
                "learn_rate_final": 0.0001,
            },
            "replay": {"capacity": 4},
        },
        base_directory=tmp_path,
    )
    settings = SelfPlayRunConfig.from_resolved(config)
    session = training_setup.prepare_training(
        settings, tmp_path / "checkpoints", parent=None, run_id="schedule-test"
    )
    learner = session.learner
    encoded = batches.states_to_batch([game.new(players=2, top=game.CARD_0)] * 2)
    batch = batches.TrainingBatch(
        encoded.spatial_inputs,
        encoded.non_spatial_inputs,
        encoded.action_masks,
        {
            "value": np.array([[1, 0], [1, 0]], dtype=np.float32),
            "policy": encoded.action_masks
            / encoded.action_masks.sum(-1, keepdims=True),
        },
    )
    session.replay.append(batch, buffer.GameProvenance(0))
    rates = []
    learner.optimizer.register_step_pre_hook(
        lambda opt, args, kwargs: rates.append(opt.param_groups[0]["lr"])
    )
    for _ in range(2):
        result = train.train_iteration(
            learner, session.replay, settings.training, 2, replay_ratio=3
        )
        assert result.learning_rates == pytest.approx((0.001, 0.0001))
    assert rates == pytest.approx([0.001, 0.00055, 0.0001] * 2)
    assert session.checkpoint_configuration["training"]["learn_rate_final"] == 0.0001
    assert (
        session.checkpoint_configuration["model"]["value_initialization"] == "neutral"
    )
    # A reporting chunk / ordinary fit does not implicitly restart online decay.
    learner.fit(session.replay, steps=1, batch_size=2)
    assert rates[-1] == 0.0001

    class Recorder:
        def record_event(self, kind, **kwargs):
            self.kind, self.metrics = kind, kwargs["metrics"]

    recorder = Recorder()
    experiment_training.RecipeRecording(recorder).training(
        session.state,
        result,
        new_positions=2,
        replay_positions=2,
    )
    assert recorder.kind == "training"
    assert recorder.metrics["training/learn_rate_start"] == 0.001
    assert recorder.metrics["training/learn_rate_end"] == 0.0001


@pytest.mark.parametrize("final", [float("nan"), 0, 0.002])
def test_invalid_decay_fails_during_configuration(tmp_path, final):
    with pytest.raises(ValueError):
        experiment_config.resolve_configuration(
            {"training": {"learn_rate_final": final}},
            base_directory=tmp_path,
        )


def test_offline_configuration_does_not_silently_accept_online_decay():
    with pytest.raises(ValueError, match="online fits"):
        experiment_config.resolve_offline_configuration(
            {"training": {"learn_rate_final": 0.0001}}
        )
