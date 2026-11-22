"""Status: experimental
Purpose: Continue training through the frozen runner with explicit native actors.
Promote when: The native backend has a maintained packaging/export contract.
"""

import logging
from pathlib import Path

import typer

from poc.inference import InferenceBackend


def launch(
    config: Path,
    runs_dir: Path,
    audit_dir: Path,
    inference_backend: InferenceBackend = InferenceBackend.NATIVE,
):
    from skyjo.experiments import selfplay_training

    from poc.backend import native
    from poc.continuation_audit import restore_gate, write
    from poc.training import native_actors

    backend = InferenceBackend(inference_backend).value
    write(
        audit_dir / "backend-selection.json",
        {
            "search": "native",
            "inference": backend,
            "native_source_digest": native.source_digest,
        },
    )
    # The learner's recorder fingerprints its frozen source and dependency lock.
    # The separate native implementation is fingerprinted in the outer plan.json.
    repository = Path(selfplay_training.__file__).resolve().parents[3]
    with (
        native_actors(backend),
        restore_gate(config, audit_dir, inference_backend=backend),
    ):
        result = selfplay_training.launch(config, runs_dir, repository=repository)
    print(f"Completed training: {result.path}", flush=True)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    typer.run(launch)
