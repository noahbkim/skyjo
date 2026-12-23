"""Construct a learner, replay and runtime state before the online loop starts."""

import dataclasses
import hashlib
import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from skyjo.learning import (
    buffer,
    checkpoint,
    continuation,
    models,
    objectives,
    observations,
)
from skyjo.learning.learner import Learner

from . import experiment_config
from .artifacts import RunArtifacts
from .settings import SelfPlayRunConfig
from .state import TrainingState

logger = logging.getLogger(__name__)


@dataclass
class TrainingSession:
    learner: Learner
    replay: buffer.ReplayBuffer
    state: TrainingState
    checkpoint_configuration: dict
    artifacts: RunArtifacts


def initialize_training_data_buffer(
    config: buffer.Config,
    initial_dataset_path: Path | None = None,
    expected_dataset_id: str | None = None,
) -> buffer.ReplayBuffer:
    from skyjo.learning import replay_io

    if initial_dataset_path is None:
        return buffer.ReplayBuffer.from_config(config)
    replay = replay_io.load_for_config(config, initial_dataset_path)
    if expected_dataset_id is not None and replay.dataset_id != expected_dataset_id:
        raise ValueError(
            "Initial replay identity changed after configuration validation"
        )
    return replay


def _prefit_student(
    session: TrainingSession, settings: SelfPlayRunConfig, checkpoints_dir: Path
) -> dict:
    """Fit the freshly initialized student before its first generation."""
    steps, batch_size = settings.prefit_steps, settings.training.batch_size
    learner, replay = session.learner, session.replay
    checkpoint_steps = set(settings.prefit_checkpoint_steps)

    def save_milestone(step: int):
        if step in checkpoint_steps:
            session.artifacts.save_checkpoint(
                checkpoints_dir / f"prefit_{step:06d}.pth",
                learner,
                session.checkpoint_configuration,
                session.state.trained(iteration=0, steps=step, batch_size=batch_size),
                role="prefit",
            )

    logger.info(
        "[PREFIT] Fitting %s steps on %s source games (%s positions)",
        steps,
        replay.game_count,
        len(replay),
    )
    scales = {} if settings.training.gradient_diagnostic else None
    started = time.perf_counter()
    details = learner.fit(
        replay,
        steps=steps,
        batch_size=batch_size,
        gradient_scales=scales,
        learning_rate_schedule=settings.training.learning_rate_schedule,
        after_step=save_milestone if checkpoint_steps else None,
    )
    seconds = time.perf_counter() - started
    logger.info("[PREFIT] Completed %s updates in %.1fs", steps, seconds)
    return {
        "source_dataset_path": str(settings.initial_dataset),
        "source_dataset_id": replay.dataset_id,
        "source_games": replay.game_count,
        "source_positions": len(replay),
        "optimizer_steps": steps,
        "sampled_positions": steps * batch_size,
        "mean_total_loss": sum(detail["total_loss"] for detail in details) / steps,
        **({"gradient_scales": scales} if scales else {}),
        "learn_rate_start": settings.optimizer.learn_rate,
        "learn_rate_end": learner.optimizer.param_groups[0]["lr"],
        "seconds": seconds,
    }


def prepare_training(
    settings: SelfPlayRunConfig,
    checkpoints_dir: Path,
    *,
    parent: continuation.Continuation | None,
    run_id: str | None,
    requested_settings: dict | None = None,
    recorder=None,
) -> TrainingSession:
    players, run_seed = settings.players, settings.seed
    training_config = settings.training
    training_data_buffer_config = settings.replay
    initial_training_dataset_path, expected_initial_dataset_id = (
        settings.initial_dataset,
        settings.dataset_id,
    )
    if settings.prefit_steps and (
        settings.prefit_steps < 0
        or initial_training_dataset_path is None
        or parent is not None
        or settings.bootstrap_checkpoint is not None
    ):
        raise ValueError(
            "Replay prefit needs a positive step count, initial dataset and fresh model"
        )
    model_settings, model_player_config = (
        dataclasses.asdict(settings.model),
        settings.contestant,
    )
    auxiliary_targets, auxiliary_objectives = (
        dataclasses.asdict(settings.auxiliary_targets),
        settings.auxiliary_objectives.weights,
    )
    learn_rate = settings.optimizer.learn_rate
    value_scale, policy_scale = (
        settings.optimizer.value_scale,
        settings.optimizer.policy_scale,
    )
    process_count = settings.execution.workers
    torch_threads_per_worker = settings.execution.threads_per_worker
    games_per_task = settings.generation.games_per_task
    expected_specs = experiment_config.target_specs(players, auxiliary_objectives)
    if (
        buffer.resolve_target_specs(
            training_data_buffer_config.target_specs,
            spatial_input_shape=training_data_buffer_config.spatial_input_shape,
            action_mask_shape=training_data_buffer_config.action_mask_shape,
        )
        != expected_specs
    ):
        raise ValueError("Replay targets do not match enabled objectives")
    checkpoint_interval = settings.schedule.checkpoint_interval
    if checkpoint_interval < 1:
        raise ValueError("checkpoint interval must be positive")
    if process_count < 1:
        raise ValueError("process_count must be positive")
    if torch_threads_per_worker < 1:
        raise ValueError("torch_threads_per_worker must be positive")
    if games_per_task < 1:
        raise ValueError("games_per_task must be positive")
    if checkpoints_dir.exists() and any(checkpoints_dir.iterdir()):
        raise ValueError("Online training requires a fresh checkpoint directory")
    training_data_buffer = initialize_training_data_buffer(
        training_data_buffer_config,
        initial_training_dataset_path,
        expected_initial_dataset_id,
    )
    learner = Learner.create(
        model_settings,
        players=players,
        device=settings.execution.device,
        auxiliary_objectives=auxiliary_objectives,
        seed=run_seed,
        learn_rate=learn_rate,
        value_scale=value_scale,
        policy_scale=policy_scale,
    )
    model, optimizer = learner.model, learner.optimizer
    bootstrap = None
    if settings.bootstrap_checkpoint is not None:
        if parent is not None or initial_training_dataset_path is not None:
            raise ValueError(
                "Weights-only bootstrap requires fresh replay and optimizer"
            )
        raw = settings.bootstrap_checkpoint.read_bytes()
        payload = checkpoint.decode_checkpoint(io.BytesIO(raw))
        source = payload["configuration"]
        source_model = dict(source["model"])
        old_shape = source_model.pop("non_spatial_input_shape", None)
        if old_shape is not None and tuple(
            old_shape
        ) != observations.get_non_spatial_input_shape(players):
            raise ValueError("Bootstrap observation shape does not match")
        if source.get("players", players) != players:
            raise ValueError("Bootstrap player count does not match")
        old_heads = source_model.pop("auxiliary_objectives", {})
        source_heads = source.get("auxiliary_objectives", old_heads)
        if old_heads and old_heads != source_heads:
            raise ValueError("Bootstrap contains conflicting auxiliary heads")
        source_model = models.resolve(source_model)
        current_model = models.resolve(model_settings)
        source_model.pop("policy_normalization")
        current_model.pop("policy_normalization")
        source_model.pop("value_initialization")
        current_model.pop("value_initialization")
        if (
            source_model != current_model
            or objectives.resolve(source_heads).weights.keys()
            != auxiliary_objectives.keys()
        ):
            raise ValueError(
                "Bootstrap model architecture or auxiliary heads do not match"
            )
        checkpoint.restore_checkpoint(payload, model=model, restore_rng=False)
        bootstrap = {
            "path": str(settings.bootstrap_checkpoint),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "source_progress": payload["progress"],
            "mode": "weights_only_fresh_replay_optimizer_rng_and_counters",
        }
    active_replay_ratio = training_config.replay_ratio
    replay_ratio_before_fill = training_config.replay_ratio
    # Retain an activated schedule only when its settings and capacity match.
    if parent is not None and training_config.replay_ratio_after_fill is not None:
        previous = parent.payload["configuration"]
        previous_training = previous["training"]
        if (
            previous.get("replay", {}).get("capacity")
            == training_data_buffer_config.max_size
            and previous_training.get("replay_ratio_before_fill")
            == replay_ratio_before_fill
            and previous_training.get("replay_ratio_after_fill")
            == training_config.replay_ratio_after_fill
        ):
            active_replay_ratio = parent.payload["continuation_state"]["replay_ratio"]
    run_configuration = {
        "requested": checkpoint.normalize_configuration(
            settings if requested_settings is None else requested_settings
        ),
        "seed": run_seed,
        "auxiliary_objectives": auxiliary_objectives or {},
        "run_id": run_id,
        "optimizer": {"type": "adam"},
        "players": players,
        "auxiliary_targets": auxiliary_targets or {"mode": "observed", "samples": 32},
        "model": dict(model_settings),
        "player": model_player_config,
        "learn": {
            "games_generated_per_iteration": (settings.generation.games_per_iteration),
            "checkpoint_interval": checkpoint_interval,
        },
        "training": {
            "batch_size": training_config.batch_size,
            "replay_ratio": training_config.replay_ratio,
            "replay_ratio_before_fill": replay_ratio_before_fill,
            "replay_ratio_after_fill": training_config.replay_ratio_after_fill,
            "learn_rate": learn_rate,
            "learn_rate_final": settings.optimizer.learn_rate_final,
            "loss": {
                "value_scale": value_scale,
                "policy_scale": policy_scale,
                "auxiliary_objectives": auxiliary_objectives or {},
            },
        },
        "replay": {"capacity": training_data_buffer_config.max_size},
    }
    if bootstrap is not None:
        run_configuration["bootstrap"] = bootstrap
    if parent is not None:
        if initial_training_dataset_path is None:
            raise ValueError("Continuation requires initial replay")
        parent.restore(model, optimizer, sampling_rng=learner.sampling_rng)
        progress = parent.progress
        checkpoint.restore_rng_state(parent.payload["rng_state"])
    else:
        progress = checkpoint.TrainingProgress()

    next_game = (
        parent.next_game(training_data_buffer)
        if parent
        else max(training_data_buffer.game_indices, default=-1) + 1
    )
    state = TrainingState(
        progress,
        inherited_progress=progress if parent else None,
        inherited_generated_positions=parent.generated_positions if parent else 0,
        next_game_index=next_game,
        replay_ratio=active_replay_ratio,
        diagnostic_done=bool(
            parent and parent.payload["continuation_state"].get("diagnostic_done")
        ),
    )
    artifacts = RunArtifacts(
        recorder,
        (checkpoints_dir.parent / "data/replay").resolve(),
        initial_dataset=initial_training_dataset_path,
        dataset_id=training_data_buffer.dataset_id,
        behavior_probes=settings.observations.behavior_probes,
    )
    session = TrainingSession(
        learner, training_data_buffer, state, run_configuration, artifacts
    )
    if settings.prefit_steps:
        session.state = dataclasses.replace(
            state, diagnostic_done=training_config.gradient_diagnostic
        )
        run_configuration["replay_prefit"] = _prefit_student(
            session, settings, checkpoints_dir
        )
        session.state = session.state.trained(
            iteration=0,
            steps=settings.prefit_steps,
            batch_size=training_config.batch_size,
        )
    return session
