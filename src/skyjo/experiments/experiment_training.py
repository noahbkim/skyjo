"""Progress and evidence recording for continuous distributed training."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import time

import numpy as np
import pandas as pd

from skyjo.analytics import explain, game_stats
from skyjo.experiments import runs
from skyjo.experiments.state import Snapshot, TrainingState
from skyjo.learning import train

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ObservationConfig:
    progress_interval_seconds: float = 0.0
    concept_interval: int = 5
    behavior_probes: bool = False

    def __post_init__(self):
        if (
            not math.isfinite(self.progress_interval_seconds)
            or self.progress_interval_seconds < 0
        ):
            raise ValueError("progress_interval_seconds must be finite and nonnegative")
        if self.concept_interval < 0:
            raise ValueError("concept_interval cannot be negative")

    def concepts_due(self, iteration: int, final_iteration: int) -> bool:
        return self.concept_interval > 0 and (
            iteration in (0, final_iteration) or iteration % self.concept_interval == 0
        )


class GenerationProgress:
    """One completion summary, with optional timed updates when interval > 0."""

    def __init__(self, total_games: int, interval: float, *, activity=None):
        self.total_games = total_games
        self.interval = interval
        self.started = time.perf_counter()
        self.activity = activity
        self.next_activity = self.started + 300 if activity else math.inf
        self.next_report = self.started + interval if interval else math.inf
        self.games = 0
        self.decisions = 0

    def wait_seconds(self) -> float | None:
        due = min(self.next_report, self.next_activity)
        return None if due == math.inf else max(0, due - time.perf_counter())

    def report(self, *, final: bool = False) -> None:
        now = time.perf_counter()
        if not final and now < min(self.next_report, self.next_activity):
            return
        elapsed = max(now - self.started, 1e-9)
        rate = self.games / elapsed
        eta = f"{(self.total_games - self.games) / rate:.1f}s" if rate else "unknown"
        if self.activity and (final or now >= self.next_activity):
            remaining = (
                f"~{round((self.total_games - self.games) / rate / 60)}m"
                if rate
                else "pending"
            )
            ending = "generation complete" if final else f"ETA {remaining}"
            self.activity(
                f"Self-play | {self.games:,}/{self.total_games:,} games | "
                f"{rate:.3f} games/s | {self.decisions / elapsed:.1f} decisions/s | {ending}"
            )
            self.next_activity = now + 3600
        if not final and now < self.next_report:
            return
        logger.info(
            "[SELF-PLAY] %s/%s games in %.1fs | %.3f games/s | %.1f decisions/s | ETA %s%s",
            self.games,
            self.total_games,
            elapsed,
            rate,
            self.decisions / elapsed,
            eta,
            " | complete" if final else "",
        )
        self.next_report = now + self.interval


@dataclasses.dataclass(frozen=True)
class PreparedGames:
    games: list[game_stats.GameStats]
    provenance: list[tuple[int, int]]
    replay_before: tuple[int, int]
    seconds: float
    training_positions: int = 0
    training_games: int = 0
    generation_metrics: dict = dataclasses.field(default_factory=dict)

    @property
    def positions(self) -> int:
        return sum(game.game_length for game in self.games)


class RecipeRecording:
    """Record metrics and histories; execution owns state and persistence."""

    def __init__(self, recorder: runs.RunRecorder | None):
        self.recorder = recorder

    def event(self, kind: str, state: TrainingState, *, metrics=None, context=None):
        if self.recorder is not None:
            self.recorder.record_event(
                kind,
                progress=state.point(),
                metrics=metrics or {},
                context={
                    "checkpoint_artifact_id": state.snapshot.artifact_id
                    if state.snapshot
                    else None,
                    **(context or {}),
                },
            )

    def training(
        self,
        state: TrainingState,
        result: train.TrainingResult,
        *,
        new_positions: int,
        replay_positions: int,
        replay_artifact: str | None = None,
    ) -> None:
        if result.gradient_scales:
            self.event(
                "gradient_scales",
                state,
                metrics=result.gradient_scales,
                context={
                    "batch": "first_actual_training_batch",
                    "scope": "shared_network",
                },
            )
        losses = result.losses
        keys = sorted({key for detail in losses for key in detail})
        mean_losses = {
            key: float(np.mean([d[key] for d in losses if key in d])) for key in keys
        }
        ratio = result.sampled_positions / new_positions if new_positions else 0.0
        passes = (
            result.sampled_positions / replay_positions if replay_positions else 0.0
        )
        rate = result.sampled_positions / result.seconds
        self.event(
            "training",
            state,
            metrics={
                **result.diagnostics,
                "training/optimizer_steps": result.steps,
                "training/sampled_positions": result.sampled_positions,
                "training/replay_ratio": ratio,
                "training/replay_equivalent_passes": passes,
                "training/positions_per_second": rate,
                "training/steps_per_second": result.steps / result.seconds,
                **(
                    {
                        "training/learn_rate_start": result.learning_rates[0],
                        "training/learn_rate_end": result.learning_rates[1],
                    }
                    if result.learning_rates is not None
                    else {}
                ),
                **{f"loss/{key}": value for key, value in mean_losses.items()},
            },
            context={
                "aggregation": "mean_over_optimizer_steps",
                "sample_counts": {key: sum(key in d for d in losses) for key in keys},
                "replay_artifact_id": replay_artifact,
            },
        )
        logger.info(
            "[TRAIN] %s new positions | %s replay positions | %s updates | %s sampled "
            "| replay ratio %.2f | %.2f replay-equivalent passes | %.0f positions/s "
            "| loss %.4f",
            new_positions,
            replay_positions,
            result.steps,
            result.sampled_positions,
            ratio,
            passes,
            rate,
            mean_losses.get("total_loss", float("nan")),
        )
        logger.debug(
            "[TRAIN] Mean losses: %s",
            {key: round(value, 5) for key, value in mean_losses.items()},
        )
        logger.debug("[TRAIN] Policy diagnostics: %s", result.diagnostics)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[TRAIN] Detailed losses:\n%s",
                pd.DataFrame.from_records(losses).describe().T,
            )

    def generation(
        self, state: TrainingState, iteration: int, games: list[game_stats.GameStats]
    ) -> dict:
        round_metrics = game_stats.summarize_games(games)
        metrics = {"generation/games": len(games), **round_metrics}
        self.event(
            "generation_completed",
            state.generated(
                games=len(games), positions=sum(g.game_length for g in games)
            ),
            metrics=metrics,
            context={"generation_iteration": iteration},
        )
        logger.info("[GAMES] %s", game_stats.format_summary(round_metrics))
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[GAMES] Detailed summaries:\n%s\n%s",
                game_stats.format_summary(round_metrics, detailed=True),
                pd.DataFrame.from_records([game.to_record_dict() for game in games])
                .describe()
                .T,
            )
        return metrics

    def iteration(
        self,
        state: TrainingState,
        *,
        prepared: PreparedGames,
        replay,
        timings: dict,
        budget_metrics: dict | None = None,
    ) -> None:
        games, before = prepared.games, prepared.replay_before
        new_positions = prepared.positions
        self.event(
            "iteration_completed",
            state,
            metrics={
                **prepared.generation_metrics,
                "generation/positions": new_positions,
                "generation/training_positions": prepared.training_positions,
                "generation/fast_positions": new_positions
                - prepared.training_positions,
                "generation/training_fraction": prepared.training_positions
                / new_positions,
                "generation/games_per_second": len(games) / timings["generation"],
                "generation/decisions_per_second": new_positions
                / timings["generation"],
                "replay/games": replay.game_count,
                "replay/positions": len(replay),
                "replay/evicted_games": max(
                    0, before[0] + prepared.training_games - replay.game_count
                ),
                "replay/evicted_positions": max(
                    0, before[1] + prepared.training_positions - len(replay)
                ),
                **{f"time/{key}_seconds": value for key, value in timings.items()},
                **(budget_metrics or {}),
            },
            context={"game_sample_count": len(games)},
        )
        logger.info(
            "[LEARN] Completed iteration %s in %.1fs",
            state.progress.iteration,
            timings["iteration"],
        )
        if budget_metrics is not None:
            logger.info(
                "[BUDGET] Elapsed %.1fs / %ss",
                budget_metrics["time/run_seconds"],
                budget_metrics["budget/max_seconds"] or "unlimited",
            )
        logger.debug("[LEARN] Phase timings (seconds): %s", timings)

    def save_rounds(
        self, state: TrainingState, prepared: PreparedGames, generation: Snapshot | None
    ) -> None:
        if self.recorder is None:
            return
        context = {
            "run_id": self.recorder.manifest["run_id"],
            "iteration": state.progress.iteration,
            "checkpoint_artifact_id": generation.artifact_id if generation else None,
            "checkpoint_path": str(generation.path) if generation else None,
        }
        records = [
            {
                **context,
                "game_index": index,
                "play_seed": seed,
                "round_number": number,
                **dataclasses.asdict(stats),
            }
            for (index, seed), game in zip(
                prepared.provenance, prepared.games, strict=True
            )
            for number, stats in enumerate(game.rounds, start=1)
        ]
        self.save_records(
            state,
            f"rounds-{context['iteration']:06d}",
            records,
            kind="round_statistics",
        )

    def save_records(
        self, state: TrainingState, name: str, records: list[dict], *, kind: str
    ) -> None:
        if self.recorder is None:
            return
        path = self.recorder.path / "metrics" / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.recorder.register_artifact(
            path,
            kind=kind,
            progress=state.point(),
            metadata={"record_count": len(records)},
        )

    def concepts(self, state: TrainingState, report: explain.ConceptReport) -> None:
        self.save_records(
            state,
            f"concepts-{state.progress.iteration:06d}",
            report.examples,
            kind="heuristic_concept_checks",
        )
        summary = report.summary()
        self.event(
            "concept_checks",
            state,
            metrics=summary,
            context={
                "interpretation": "heuristic concepts, not calibrated playing strength"
            },
        )
        logger.info(
            "[CONCEPTS] Heuristic checks: %s/%s target actions | mean target probability %.3f",
            summary["target_action_matches"],
            summary["example_count"],
            summary["mean_target_probability"],
        )
        logger.debug("[CONCEPTS] Examples: %s", report.examples)
