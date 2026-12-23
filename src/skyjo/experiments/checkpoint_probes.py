"""Run the frozen behavioral panel on a saved checkpoint during training."""

from skyjo.analytics.behavior_probes import evaluate_model, load_suite, summarize
from skyjo.learning.randomness import preserve_rng

from . import runs
from .contestants import load_model
from .state import Snapshot, TrainingState

_TRAJECTORY_CELLS = {
    ("build", "build_joint"): [{"rank": 10, "buried": 0}, {"rank": 10, "buried": 8}],
    ("replay", "break_pair"): [{"stage": "pair", "turn": 25}],
    ("draw", "keep"): [{"incoming": rank} for rank in (2, 3, 4)],
    ("opening", "below"): [
        {"chooser": "first", "first_card": rank} for rank in (2, 10)
    ],
    ("score_build", "build_joint"): [
        {"maximum": 90, "standing": s} for s in ("ahead", "behind")
    ],
}


def _trajectory_metrics(summary):
    """Publish selected interpretable probabilities alongside the complete report."""
    metrics = {}
    for row in summary:
        family, metric, tags = row["family"], row["metric"], row["tags"]
        if tags in _TRAJECTORY_CELLS.get((family, metric), ()):
            labels = "/".join(f"{key}={value}" for key, value in tags.items())
            metrics[f"{family}/{metric}/{labels}"] = row["value"]
    return metrics


class CheckpointProbes:
    def __init__(self):
        self.suite = None

    def save(self, snapshot: Snapshot, state: TrainingState, role, recorder):
        # Load the exact saved weights on CPU, including for native/MPS runs.
        # Model construction consumes global RNG; the learner owns that stream.
        with preserve_rng():
            if self.suite is None:
                self.suite = load_suite()
            rows = evaluate_model(load_model(snapshot.path), self.suite)
        summary = summarize(rows)
        root = snapshot.path.parent.parent
        report = root / "metrics" / f"behavior-{snapshot.path.stem}.json"
        report.parent.mkdir(exist_ok=True)
        source = {
            "checkpoint": str(snapshot.path.relative_to(root)),
            "checkpoint_artifact_id": snapshot.artifact_id,
            "checkpoint_sha256": runs.file_digest(snapshot.path),
            "role": role,
            "suite_version": self.suite.version,
            "suite_sha256": self.suite.sha256,
        }
        point = state.point()
        runs._atomic_json(
            report,
            {**source, "progress": point, "rows": rows, "summary": summary},
        )
        if recorder is not None:
            artifact_id = recorder.register_artifact(
                report, kind="behavior_probes", progress=point, metadata=source
            )
            recorder.record_event(
                "behavior_probes",
                progress=point,
                metrics=_trajectory_metrics(summary),
                context={
                    **source,
                    "report_artifact_id": artifact_id,
                    "path": str(report.relative_to(root)),
                },
            )
