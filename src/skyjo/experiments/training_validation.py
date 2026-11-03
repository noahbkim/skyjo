"""Frozen checkpoint diagnostics and relative matches between training iterations."""

import hashlib
import json
import logging
import time
import traceback
from pathlib import Path

import torch

from skyjo.learning import checkpoint
from skyjo.search.value_player import ValueConfig

from . import contestants, evaluation, runs, validation_lineage
from .validation_panels import evaluate_panels, load_panels
from .validation_tactics import evaluate_tactics

logger = logging.getLogger(__name__)


def fingerprint(value):
    encoded = json.dumps(
        checkpoint.normalize_configuration(value), sort_keys=True, allow_nan=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


class RoutineValidator:
    """Own evaluation artifacts only; the learner and its replay are never passed in."""

    def __init__(self, config, directory, search, *, recorder=None, monitor=None):
        self.config, self.directory, self.search = config, Path(directory), search
        self.recorder, self.monitor = recorder, monitor
        self.positions, self.panels, sources = load_panels(config)
        source = Path(__file__).resolve().parents[1]
        code = {
            str(p.relative_to(source)): runs.file_digest(p)
            for p in sorted(source.rglob("*.py"))
        }
        self.protocol = checkpoint.normalize_configuration(
            {
                "version": 1,
                "settings": config,
                "search": search,
                "sources": sources,
                "code_sha256": fingerprint(code),
            }
        )
        self.protocol_hash = fingerprint(self.protocol)
        self.directory.mkdir(parents=True, exist_ok=True)
        runs._atomic_json(
            self.directory / f"protocol-{self.protocol_hash}.json", self.protocol
        )

    def _event(self, kind, state, **context):
        if self.recorder:
            self.recorder.record_event(kind, progress=state.point(), context=context)

    def _job(self, name, candidate, control, state, operation):
        identity = {
            "protocol": self.protocol_hash,
            "candidate": candidate["sha256"],
            "control": control["sha256"] if control else None,
            "name": name,
        }
        key = fingerprint(identity)
        relative = Path(f"{candidate['iteration']:06d}") / f"{name}-{key}.json"
        destination = self.directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        cache = Path(candidate["path"]).parent.parent / "metrics/validation" / relative
        for source in dict.fromkeys([destination, cache]):
            if source.exists():
                try:
                    saved = json.loads(source.read_text())
                    if (
                        saved.get("identity") == identity
                        and saved.get("status") == "complete"
                    ):
                        runs._atomic_json(destination, saved)
                        if self.recorder:
                            self.recorder.register_artifact(
                                destination,
                                kind="routine_validation",
                                progress=state.point(),
                            )
                        self._event(
                            "validation_job_reused",
                            state,
                            name=name,
                            path=str(destination),
                        )
                        return {
                            "name": name,
                            "status": "complete",
                            "path": str(destination),
                            "summary": saved["summary"],
                            "reused": True,
                        }
                except (OSError, ValueError, KeyError):
                    logger.warning(
                        "[VALIDATION] Ignoring invalid cached result %s", source
                    )
        header = {
            "identity": identity,
            "candidate": candidate,
            "control": control,
            "started_at": runs.utc_now(),
            "status": "running",
        }
        runs._atomic_json(destination, header)
        self._event("validation_job_started", state, name=name, path=str(destination))
        started = time.perf_counter()
        count = 0
        if self.monitor:
            self.monitor.progress(
                0,
                self.config.games if control else 1,
                "games" if control else "checks",
                detail=name,
                force=True,
            )
        try:
            for item in [candidate, *([control] if control else [])]:
                if runs.file_digest(Path(item["path"])) != item["sha256"]:
                    raise ValueError("Validation checkpoint hash mismatch")
            with destination.with_suffix(".games.jsonl").open("w") as stream:

                def on_game(record):
                    nonlocal count
                    count += 1
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                    stream.flush()
                    if self.monitor:
                        self.monitor.progress(
                            count, self.config.games, "games", detail=name
                        )

                result, summary = operation(on_game)
            saved = {
                **header,
                "status": "complete",
                "completed_at": runs.utc_now(),
                "seconds": time.perf_counter() - started,
                "result": result,
                "summary": summary,
            }
            runs._atomic_json(destination, saved)
            if self.recorder:
                self.recorder.register_artifact(
                    destination, kind="routine_validation", progress=state.point()
                )
            self._event(
                "validation_job_completed",
                state,
                name=name,
                path=str(destination),
                summary=summary,
            )
            return {
                "name": name,
                "status": "complete",
                "path": str(destination),
                "summary": summary,
                "reused": False,
            }
        except Exception as error:
            failed = {
                **header,
                "status": "failed",
                "seconds": time.perf_counter() - started,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "completed_games": count,
            }
            runs._atomic_json(destination, failed)
            self._event(
                "validation_job_failed",
                state,
                name=name,
                path=str(destination),
                error=str(error),
            )
            logger.exception(
                "[VALIDATION] %s failed; checkpoint remains saved; training will continue",
                name,
            )
            return {
                "name": name,
                "status": "failed",
                "path": str(destination),
                "error": str(error),
            }

    def _diagnostic(self, candidate, kind):
        model = contestants.load_model(Path(candidate["path"]))
        if kind == "predictions":
            result = evaluate_panels(model, self.panels)
            summary = {
                f"{panel}/{key}": value
                for panel, metrics in result["panels"].items()
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            }
        else:
            result = evaluate_tactics(model, self.positions, self.config, self.search)
            summary = result["summary"]
        return result, summary

    def _match(self, candidate, control, mode, on_game, *, temperature=0.0):
        def contestant(item):
            return contestants.ContestantConfig(
                checkpoint=item["path"],
                mode=mode,
                temperature=temperature,
                value=ValueConfig(boundary_samples=self.config.boundary_samples)
                if mode == "value"
                else ValueConfig(),
            )

        config = evaluation.EvaluationConfig(
            contestant(control),
            contestant(candidate),
            seed_count=self.config.games // 2,
            seed=self.config.seed,
            workers=self.config.workers,
            threads=self.config.threads,
        )
        result = evaluation.evaluate_checkpoints(config, on_game=on_game).to_dict()
        summary = {
            **evaluation.paired_summary(result["games"], seed=self.config.seed),
            "games_per_second": result["games_per_second"],
            "seconds": result["evaluation_seconds"],
            "temperature": temperature,
            "round_behavior": result["round_behavior"],
        }
        return result, summary

    def evaluate(self, state, candidate, *, include_matches=True):
        rng, threads = checkpoint.capture_rng_state(), torch.get_num_threads()
        started, jobs = time.perf_counter(), []
        if self.monitor:
            self.monitor.validation(
                {"status": "running", "iteration": candidate["iteration"], "jobs": jobs}
            )
        try:
            torch.set_num_threads(self.config.threads)
            for kind, enabled in [
                ("predictions", bool(self.panels)),
                ("tactics", bool(self.positions)),
            ]:
                if enabled:
                    jobs.append(
                        self._job(
                            kind,
                            candidate,
                            None,
                            state,
                            lambda on_game, kind=kind: self._diagnostic(
                                candidate, kind
                            ),
                        )
                    )
            if include_matches and self.config.components:
                for lag in self.config.lags:
                    try:
                        control = validation_lineage.opponent(
                            state.validation_lineage, candidate["iteration"], lag
                        )
                    except (OSError, ValueError) as error:
                        jobs.append(
                            {
                                "name": f"lag-{lag}",
                                "status": "failed",
                                "error": str(error),
                            }
                        )
                        logger.warning("[VALIDATION] lag %s failed: %s", lag, error)
                        continue
                    if control is None:
                        jobs.append(
                            {
                                "name": f"lag-{lag}",
                                "status": "skipped",
                                "reason": f"exact checkpoint {candidate['iteration'] - lag} unavailable in this lineage",
                            }
                        )
                        logger.info(
                            "[VALIDATION] t-%s skipped: exact opponent unavailable", lag
                        )
                        continue
                    comparisons = [
                        ("policy", "policy", self.config.policy_temperature),
                        ("value", "value", 0.0),
                    ]
                    if (
                        self.config.policy_temperature > 0
                        and self.config.greedy_policy_interval
                        and candidate["iteration"] % self.config.greedy_policy_interval
                        == 0
                    ):
                        comparisons.append(("policy-greedy", "policy", 0.0))
                    for label, mode, temperature in comparisons:
                        name = f"{label}-lag-{lag}"
                        job = self._job(
                            name,
                            candidate,
                            control,
                            state,
                            lambda on_game, control=control, mode=mode, temperature=temperature: (
                                self._match(
                                    candidate,
                                    control,
                                    mode,
                                    on_game,
                                    temperature=temperature,
                                )
                            ),
                        )
                        jobs.append(job)
                        if job["status"] == "complete":
                            m = job["summary"]
                            behavior = m["round_behavior"]
                            rates = behavior["doubling_rate"]
                            logger.info(
                                "[VALIDATION] %s T=%g vs t-%s | %s games | win %.1f%% [%.1f, %.1f] | margin %+.2f points | %.2f games/s | no-progress %s | doubled new/old %.1f%%/%.1f%%%s",
                                label,
                                temperature,
                                lag,
                                m["games"],
                                100 * m["variant_win_credit"],
                                100 * m["win_credit_ci95"][0],
                                100 * m["win_credit_ci95"][1],
                                m["control_minus_variant_points"],
                                m["games_per_second"],
                                f"{100 * behavior['no_progress_rate']:.1f}%"
                                if behavior["no_progress_rate"] is not None
                                else "n/a",
                                100 * rates["variant"],
                                100 * rates["control"],
                                " (cached)" if job["reused"] else "",
                            )
        finally:
            torch.set_num_threads(threads)
            checkpoint.restore_rng_state(rng)
        report = {
            "status": "degraded"
            if any(j["status"] == "failed" for j in jobs)
            else "complete",
            "iteration": candidate["iteration"],
            "candidate": candidate,
            "protocol": self.protocol_hash,
            "seconds": time.perf_counter() - started,
            "jobs": jobs,
        }
        (self.directory / f"{candidate['iteration']:06d}").mkdir(
            parents=True, exist_ok=True
        )
        runs._atomic_json(
            self.directory / f"{candidate['iteration']:06d}/summary.json", report
        )
        self._event("validation_completed", state, **report)
        for job in jobs:
            if job["status"] == "complete" and job["name"] in (
                "predictions",
                "tactics",
            ):
                if job["name"] == "tactics":
                    text = " | ".join(
                        f"{name} {m['accepted']}/{m['scored']} (unvisited expected {m['unvisited_expected_moves']}, Q disagreements {m['selection_q_disagreements']})"
                        for name, m in job["summary"].items()
                    )
                else:
                    text = " | ".join(
                        f"{name}={value:.4g}"
                        for name, value in job["summary"].items()
                        if not name.endswith(("/positions", "/games"))
                    )
                logger.info("[VALIDATION] %s | %s", job["name"], text)
        return report
