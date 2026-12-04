# Skyjo

Play Skyjo, train a neural player through self-play, or compare checkpoints.
The default trainer uses Python search and PyTorch. The optional C++ backend
accelerates two-player search and inference on CPU. [Native setup](native_backend/README.md)

## Play against the AI

From the repository root, launch the terminal game with uv. It sets up Python 3.12
and the game dependencies on the first run. [Install uv](https://docs.astral.sh/uv/)

```sh
uv run --locked --no-dev python -m skyjo.ui
```

Press **Enter** on **Play** for a two-player game against CP13, the bundled
204,156-parameter opponent. Choose **Below** or **Right** for your opening
reveal. The AI takes its turn automatically. Change the seed on the setup
screen for a different deal.
[Game rules](RULES.md) · [Controls and model results](docs/interactive.md)

## Train and test

```sh
uv sync --locked --group dev
uv run python distributed_main.py --config configs/smoke.toml --allow-dirty
uv run pytest
```

The smoke recipe plays two games, fits the model and saves a checkpoint and
replay under `.runs/`. Use a clean commit for a recorded research run.

## Repository map

- `src/skyjo/engine/` owns rules and legal moves. `search/` chooses actions and
  `simulation/` plays complete games. [Search strategies](docs/search-strategies.md)
- `src/skyjo/learning/` builds targets, stores replay and fits models.
  `experiments/` runs training and checkpoint comparisons. [Recipes](configs/) · [Experiments](docs/experiments.md)
- `native_backend/` holds the C++ implementation and its Python adapters.
  `src/skyjo2/` is the separate prototype.
