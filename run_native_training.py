"""Status: experimental
Purpose: Continue training through the frozen runner with explicit native actors.
Promote when: The native backend has a maintained packaging/export contract.
"""

import logging
from pathlib import Path

import typer


def launch(config: Path, runs_dir: Path, audit_dir: Path):
    from skyjo.experiments import selfplay_training

    from poc.continuation_audit import install_restore_gate
    from poc.training import install

    install()
    install_restore_gate(config, audit_dir)
    # The learner's recorder fingerprints its frozen source and dependency lock.
    # The separate native implementation is fingerprinted in the outer plan.json.
    repository = Path(selfplay_training.__file__).resolve().parents[3]
    result = selfplay_training.launch(config, runs_dir, repository=repository)
    print(f"Completed training: {result.path}", flush=True)
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    typer.run(launch)
