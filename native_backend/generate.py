"""Status: experimental. Purpose: Generate actual replay shards with CPU processes.
Promote when: this backend is selected for production integration.
"""

import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).parent / "reference/src"))


def generate(
    checkpoint: Path = Path("inputs/checkpoint.pth"),
    output: Path = Path("results/generated"),
    workers: int = 2,
    games: int = 32,
    games_per_task: int = 8,
    concurrency: int = 8,
    iterations: int = 128,
    seed: int = 20261124,
):
    from poc.parallel import run

    result = run(
        checkpoint=checkpoint,
        output=output,
        workers=workers,
        games=games,
        games_per_task=games_per_task,
        concurrency=concurrency,
        iterations=iterations,
        seed=seed,
    )
    print({k: v for k, v in result.items() if k != "records"}, flush=True)


if __name__ == "__main__":
    typer.run(generate)
