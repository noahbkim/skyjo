"""Continue a recorded Python training run with audited native actors."""

import logging
from functools import partial
from pathlib import Path
from typing import Annotated

import typer

from native_backend.poc.inference import InferenceBackend


def launch(
    config: Path,
    runs_dir: Path,
    audit_dir: Path,
    inference_backend: InferenceBackend = InferenceBackend.NATIVE,
    activity_log: Path | None = None,
    prepare_only: Annotated[
        bool,
        typer.Option(
            help="Snapshot the parent and replay into a new audit receipt, then exit."
        ),
    ] = False,
):
    """Use --prepare-only CONFIG RUNS_DIR AUDIT_DIR to pin the parent and replay.

    Repeat the command without --prepare-only to start the audited continuation.
    """
    from native_backend.poc.backend import native
    from native_backend.poc.continuation_audit import (
        audited_replay_saver,
        prepare_receipt,
        write,
    )
    from native_backend.poc.training import play_games_locally
    from skyjo.experiments import selfplay_training

    if prepare_only:
        receipt = prepare_receipt(config, audit_dir)
        typer.echo(f"Prepared {receipt}")
        return receipt

    backend = InferenceBackend(inference_backend).value
    write(
        audit_dir / "backend-selection.json",
        {
            "search": "native",
            "inference": backend,
            "native_source_digest": native.source_digest,
        },
    )
    repository = Path(selfplay_training.__file__).resolve().parents[3]
    result = selfplay_training.launch(
        config,
        runs_dir,
        repository=repository,
        entrypoint="native_backend/run_native_training.py:launch",
        activity_path=activity_log,
        worker=partial(play_games_locally, inference_backend=backend),
        save_replay=audited_replay_saver(config, audit_dir, inference_backend=backend),
    )
    print(f"Completed training: {result.path}", flush=True)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    typer.run(launch)
