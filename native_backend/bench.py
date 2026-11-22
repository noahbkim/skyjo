"""Status: experimental. Purpose: Reproduce isolated self-play generation timings.
Promote when: throughput and equivalence results warrant production integration.
"""

import sys
from pathlib import Path

import typer

sys.path.insert(0, str(Path(__file__).parent / "reference/src"))


def benchmark(
    checkpoint: Path = Path("inputs/checkpoint.pth"),
    output: Path = Path("results/benchmark.json"),
    variant: str = "reference,native,native-traced",
    games: int = 8,
    concurrency: int = 8,
    iterations: int = 128,
    seed: int = 20261122,
    repeats: int = 1,
    save_replay: bool = False,
):
    from poc.benchmark import benchmark as run

    return run(
        checkpoint=checkpoint,
        output=output,
        variant=variant,
        games=games,
        concurrency=concurrency,
        iterations=iterations,
        seed=seed,
        repeats=repeats,
        save_replay=save_replay,
    )


if __name__ == "__main__":
    typer.run(benchmark)
