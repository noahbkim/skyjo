"""Quiet parent-process progress, atomic live status and compact iteration history."""

import json
import logging
import time
from pathlib import Path

from . import runs

logger = logging.getLogger(__name__)


class RunProgress:
    def __init__(self, directory, budget, *, enabled, recorder=None, parent=None):
        self.directory, self.budget, self.enabled = Path(directory), budget, enabled
        self.recorder = recorder
        self.data = {
            "status": "running",
            "validation": {"status": "not_started"},
            "last_work_completed_at": None,
        }
        self.previous = {}
        self.last_write = 0.0
        self.work_started = time.perf_counter()
        self.last_logged_fraction = 0.0
        self.last_log = self.work_started
        if enabled:
            self.directory.mkdir(parents=True, exist_ok=True)
            if parent:
                history = (
                    Path(parent.provenance["checkpoint_path"]).parent.parent
                    / "metrics/iterations.jsonl"
                )
                if history.exists():
                    for line in history.read_text().splitlines():
                        row = json.loads(line)
                        if row["iteration"] <= parent.progress.iteration:
                            self.previous = row["metrics"]

    def _event(self, name, context):
        if self.recorder:
            self.recorder.record_event(
                name,
                progress={"iteration": self.data.get("iteration", 0)},
                context=context,
            )

    def _write(self):
        if not self.enabled:
            return
        self.last_write = time.perf_counter()
        elapsed = self.budget.elapsed()
        self.data.update(
            updated_at=runs.utc_now(),
            elapsed_seconds=elapsed,
            remaining_seconds=max(0.0, self.budget.max_seconds - elapsed)
            if self.budget.max_seconds
            else None,
        )
        runs._atomic_json(self.directory / "status.json", self.data)

    def phase(self, name, iteration):
        if not self.enabled:
            return
        self.data.update(
            phase=name, iteration=iteration, phase_started_at=runs.utc_now(), work=None
        )
        self.work_started = time.perf_counter()
        self.last_logged_fraction, self.last_log = 0.0, self.work_started
        logger.info("[PHASE] Iteration %s | %s", iteration, name)
        self._event("phase_started", {"phase": name})
        self._write()

    def progress(self, completed, total, unit, *, detail=None, force=False):
        if not self.enabled:
            return
        now = time.perf_counter()
        previous = self.data.get("work") or {}
        if previous and (
            previous.get("detail") != detail or previous.get("unit") != unit
        ):
            self.work_started = now
            previous = {}
            force = True
        elif not previous:
            # First returned task must include the time since the phase started.
            if detail is not None:
                self.work_started = now
            force = True
        if completed > previous.get("completed", 0):
            self.data["last_work_completed_at"] = runs.utc_now()
        elapsed = max(now - self.work_started, 1e-9)
        rate = completed / elapsed
        eta = (
            (total - completed) / rate
            if completed >= max(1, total * 0.25) and rate
            else None
        )
        self.data["work"] = {
            "detail": detail,
            "completed": completed,
            "total": total,
            "unit": unit,
            "elapsed_seconds": elapsed,
            "per_second": rate,
            "eta_seconds": eta,
            "counting": "returned task results"
            if self.data.get("phase") == "generation"
            else "completed work",
        }
        if force or now - self.last_write >= 60 or completed == total:
            self._write()
            self._event("phase_progress", self.data["work"])
        fraction = completed / total if total else 1.0
        if self.data.get("phase") == "training" and (
            completed == total
            or (
                now - self.last_log >= 60
                and fraction >= self.last_logged_fraction + 0.1
            )
        ):
            logger.info(
                "[TRAIN] %s/%s updates | %.2f steps/s | ETA %s",
                completed,
                total,
                rate,
                f"~{eta:.0f}s" if eta is not None else "pending",
            )
            self.last_log, self.last_logged_fraction = now, fraction

    def idle(self):
        # A heartbeat updates liveness only, never completed counts or rate estimates.
        if self.enabled and time.perf_counter() - self.last_write >= 60:
            self._write()

    def checkpoint(self, snapshot, iteration):
        if self.enabled:
            self.data["latest_checkpoint"] = {
                "path": str(snapshot.path),
                "iteration": iteration,
                "artifact_id": snapshot.artifact_id,
            }
            self._write()

    def validation(self, report):
        if self.enabled:
            self.data["validation"] = report
            self._write()

    def finish_iteration(self, state, metrics, validation):
        if not self.enabled:
            return
        metrics = dict(metrics)
        if validation:
            for job in validation["jobs"]:
                if job["name"] == "predictions" and job["status"] == "complete":
                    metrics.update(
                        {
                            f"prediction/{key}": value
                            for key, value in job["summary"].items()
                        }
                    )
        deltas = {
            key: value - self.previous[key]
            for key, value in metrics.items()
            if key.startswith(("loss/", "policy/", "prediction/"))
            and isinstance(value, (int, float))
            and isinstance(self.previous.get(key), (int, float))
        }
        row = {
            "iteration": state.progress.iteration,
            "updated_at": runs.utc_now(),
            "metrics": metrics,
            "deltas": deltas,
            "validation": validation,
            "checkpoint": self.data.get("latest_checkpoint"),
        }
        path = self.directory / "metrics/iterations.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.previous = metrics
        interesting = {
            key: round(value, 5)
            for key, value in deltas.items()
            if key.startswith(("loss/", "prediction/"))
        }
        if interesting:
            logger.info(
                "[CHANGE] Since previous iteration (comparable metrics) | %s",
                json.dumps(interesting, sort_keys=True),
            )
        self.data["latest_iteration"] = row
        self.data["work"] = None
        self._write()

    def complete(self):
        if self.enabled:
            self.data.update(status="complete", phase="complete", work=None)
            self._write()
