"""The optional checkpoint panel reproduces standalone inference during fitting."""

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from skyjo.experiments import contestants, experiment_config, runs, training_setup
from skyjo.experiments.settings import SelfPlayRunConfig
from skyjo.learning import checkpoint, randomness


@pytest.mark.parametrize("enabled", [False, True])
def test_saved_checkpoint_probes_preserve_training_and_match_standalone(
    tmp_path, enabled
):
    repository = Path(__file__).resolve().parents[1]
    smoke = experiment_config.load_configuration(repository / "configs/smoke.toml")[1]
    if enabled:
        smoke["validation"]["behavior_probes"] = True
    config = experiment_config.resolve_configuration(smoke, base_directory=repository)
    run = runs.RunRecorder(tmp_path, {"run_id": "test"})
    directory = tmp_path / "checkpoints"
    session = training_setup.prepare_training(
        SelfPlayRunConfig.from_resolved(config),
        directory,
        parent=None,
        run_id="test",
        recorder=run,
    )
    learner = session.learner
    learner.model.train()
    next(learner.model.parameters()).sum().backward()
    learner.optimizer.step()
    state = session.state.trained(iteration=0, steps=1, batch_size=16)

    def random_draws():
        return random.random(), np.random.random(), torch.rand(1).item()

    with randomness.preserve_rng():
        expected_draws = random_draws()
    saved = session.artifacts.save_checkpoint(
        directory / "prefit_000001.pth",
        learner,
        session.checkpoint_configuration,
        state,
        role="prefit",
    )
    payload = checkpoint.decode_checkpoint(saved.path)
    assert learner.model.training and random_draws() == expected_draws
    assert learner.sampling_rng.bit_generator.state == payload["sampling_rng_state"]
    torch.testing.assert_close(
        learner.model.state_dict(), payload["model_state_dict"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        learner.optimizer.state_dict(), payload["optimizer_state_dict"], rtol=0, atol=0
    )

    events = [
        e
        for line in (tmp_path / "trajectory.jsonl").read_text().splitlines()
        if (e := json.loads(line))["kind"] == "behavior_probes"
    ]
    if not enabled:
        assert not events and not list(tmp_path.glob("metrics/behavior-*"))
        return

    from skyjo.analytics.behavior_probes import evaluate_model, load_suite, summarize

    (event,) = events
    result = json.loads((tmp_path / event["context"]["path"]).read_text())
    assert result["checkpoint_artifact_id"] == saved.artifact_id
    assert result["checkpoint_sha256"] == runs.file_digest(saved.path)
    assert result["role"] == "prefit" and result["progress"]["optimizer_steps"] == 1
    suite = load_suite()
    assert result["suite_sha256"] == suite.sha256
    expected = evaluate_model(contestants.load_model(saved.path), suite)
    assert result["rows"] == json.loads(json.dumps(expected))
    assert result["summary"] == json.loads(json.dumps(summarize(expected)))
    assert event["metrics"]["replay/break_pair/stage=pair/turn=25"] == next(
        row["value"]
        for row in result["summary"]
        if row["family"] == "replay"
        and row["metric"] == "break_pair"
        and row["tags"] == {"stage": "pair", "turn": 25}
    )
