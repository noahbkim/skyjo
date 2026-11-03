"""Exact iteration identities within a training lineage, including legacy parents."""

import json
from pathlib import Path

from .runs import file_digest


def reference(path, iteration):
    path = Path(path).resolve()
    return {"iteration": iteration, "path": str(path), "sha256": file_digest(path)}


def remember(history, item, max_lag):
    records = {r["iteration"]: r for r in history}
    records[item["iteration"]] = item
    return tuple(
        records[i]
        for i in sorted(records)
        if item["iteration"] - max_lag <= i <= item["iteration"]
    )


def parent_history(parent, max_lag):
    if parent is None:
        return ()
    iteration = parent.progress.iteration
    records = {
        r["iteration"]: r
        for r in parent.payload.get("continuation_state", {}).get(
            "validation_lineage", ()
        )
        if r["iteration"] <= iteration
    }
    path = Path(parent.provenance["checkpoint_path"])
    # Only this parent's own run catalog is eligible; never scan other runs.
    catalog = path.parent.parent / "artifacts.jsonl"
    if catalog.exists():
        for line in catalog.read_text().splitlines():
            row = json.loads(line)
            index = row.get("progress", {}).get("iteration")
            if (
                row.get("kind") == "registered"
                and row.get("artifact_kind") == "checkpoint"
                and index is not None
                and iteration - max_lag <= index < iteration
            ):
                records.setdefault(
                    index,
                    {
                        "iteration": index,
                        "path": str((catalog.parent / row["path"]).resolve()),
                        "sha256": row["sha256"],
                    },
                )
    current = {
        "iteration": iteration,
        "path": str(path.resolve()),
        "sha256": parent.provenance["checkpoint_sha256"],
    }
    return remember(records.values(), current, max_lag)


def opponent(history, iteration, lag):
    """Missing references are explicit; a changed existing file is never accepted."""
    selected = next((r for r in history if r["iteration"] == iteration - lag), None)
    if selected is None or not Path(selected["path"]).exists():
        return None
    if file_digest(Path(selected["path"])) != selected["sha256"]:
        raise ValueError(f"Validation opponent changed: {selected['path']}")
    return selected
