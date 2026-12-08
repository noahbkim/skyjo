"""Read the latest recorded lifecycle of local experiments from small JSON receipts."""

import json
from collections.abc import Sequence
from pathlib import Path

# A controller or run manifest describes the experiment itself. A queue or
# watcher describes its own lifecycle and may still say "launched" long after a run ends.
_RECEIPTS = (
    "status.json",
    "run.json",
    "generator-status.json",
    "progress.json",
    "queue-status.json",
    "watch-status.json",
)
_COUNT_UNITS = {"games", "positions", "jobs", "steps", "iteration", "parts", "openings"}
_OTHER_COUNTS = {
    "cp",
    "final_checkpoint",
    "fits",
    "fit_index",
    "step",
    "total",
    "remaining",
    "in_flight",
}


def _receipt(directory: Path) -> Path | None:
    return next(
        (directory / name for name in _RECEIPTS if (directory / name).is_file()), None
    )


def _string(record: dict, *names: str) -> str | None:
    return next(
        (record[k] for k in names if isinstance(record.get(k), str) and record[k]), None
    )


def _read(source: Path) -> dict:
    try:
        record = json.loads(source.read_bytes())
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read status receipt {source}: {error}") from error
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {source}")  # noqa: TRY004 -- invalid file contents

    state = _string(record, "state", "status")
    if state is None and isinstance(record.get("complete"), bool):
        state = "complete" if record["complete"] else "incomplete"
    progress = {
        k: v
        for k, v in record.items()
        if type(v) in (int, float)
        and (k in _OTHER_COUNTS or _COUNT_UNITS.intersection(k.split("_")))
    }
    for field in ("final_progress", "progress"):
        nested = record.get(field)
        if isinstance(nested, dict):
            progress.update(
                {k: v for k, v in nested.items() if type(v) in (int, float)}
            )
    if isinstance(record.get("completed"), list):
        progress["completed_count"] = len(record["completed"])
    detail = _string(record, "reason", "error", "stopping_reason")
    if detail is None and isinstance(record.get("error"), dict):
        detail = _string(record["error"], "message", "exception")

    return {
        "run": str(source.parent),
        "source": str(source),
        "state": state or "unknown",
        "phase": _string(record, "job", "phase", "stage"),
        "updated": _string(
            record,
            "updated",
            "updated_at",
            "updated_utc",
            "finished_at",
            "finished",
            "completed",
            "completed_at",
            "stopped",
            "started_at",
            "started",
            "created_at",
        ),
        "progress": progress,
        "detail": detail,
    }


def collect_status(
    paths: Sequence[Path] = (), *, root: Path = Path(".runs"), limit: int = 8
) -> list[dict]:
    """Inspect selected directories/receipts in order, or the most recently written receipts.

    Discovery considers only immediate run directories and opens at most `limit`
    receipts. Explicit paths are independent of the discovery root and limit.
    """
    if paths:
        sources = []
        for path in paths:
            path = Path(path).resolve()
            if path.is_dir() and (source := _receipt(path)) is not None:
                sources.append(source)
            elif path.is_file() and path.name in _RECEIPTS:
                sources.append(path)
            else:
                raise ValueError(
                    f"No recognized status receipt at {path} (expected {', '.join(_RECEIPTS)})"
                )
    else:
        root = Path(root).resolve()
        if not root.is_dir():
            raise ValueError(f"Runs directory does not exist: {root}")
        if limit < 1:
            raise ValueError("limit must be positive")
        sources = sorted(
            (
                source
                for child in root.iterdir()
                if child.is_dir() and (source := _receipt(child)) is not None
            ),
            key=lambda source: (source.stat().st_mtime_ns, source),
            reverse=True,
        )[:limit]
    return [_read(source) for source in sources]
