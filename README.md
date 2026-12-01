# Skyjo

Play Skyjo, train a neural player through self-play, or compare checkpoints.
The default trainer uses Python search and PyTorch. The optional C++ backend
accelerates two-player search and inference on CPU. [Native setup](native_backend/README.md)

## Quick start

With Python 3.12+ and [uv](https://docs.astral.sh/uv/), run these from the repository root.

```sh
uv sync --locked --group dev
uv run python -m skyjo.ui                        # Play, watch or replay a game
uv run python distributed_main.py --config configs/smoke.toml --allow-dirty
uv run pytest
```

The smoke recipe plays two games, fits the model and saves a checkpoint and
replay under `.runs/`. Use a clean commit for a recorded research run.
[Game rules](RULES.md) · [Terminal controls](docs/interactive.md#table-controls)

## Repository map

- `src/skyjo/engine/` owns rules and legal moves. `search/` chooses actions and
  `simulation/` plays complete games. [Search strategies](docs/search-strategies.md)
- `src/skyjo/learning/` builds targets, stores replay and fits models.
  `experiments/` runs training and checkpoint comparisons. [Recipes](configs/) · [Experiments](docs/experiments.md)
- `native_backend/` holds the C++ implementation and its Python adapters.
  `src/skyjo2/` is the separate prototype.
