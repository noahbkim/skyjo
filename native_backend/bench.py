"""Compare Python and compiled self-play on complete games."""

from pathlib import Path

import typer

ROOT = Path(__file__).resolve().parent


def benchmark(
    checkpoint: Path = ROOT / "inputs/checkpoint.pth",
    output: Path = ROOT.parent / ".runs/native-benchmark.json",
    variant: str = "reference,native-all",
    games: int = 8,
    concurrency: int = 8,
    iterations: int = 128,
    seed: int = 20261122,
    repeats: int = 1,
    save_replay: bool = False,
):
    from native_backend.poc.benchmark import benchmark as run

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
