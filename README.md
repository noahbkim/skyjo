# Skyjo

Play Skyjo, train a neural player through self-play, or compare checkpoints.
The terminal game uses C++ search and inference on CPU when available.
The default trainer uses Python search and PyTorch. [Native setup](native_backend/README.md)

## Play against the AI

From the repository root, launch the terminal game with uv. It sets up Python 3.12
and the game dependencies on the first run. [Install uv](https://docs.astral.sh/uv/)

```sh
uv run --locked --no-dev python -m skyjo.ui
```

Press **Enter** on **Play** for a two-player game against CP13, the bundled
204,156-parameter opponent. Choose **Below** or **Right** for your opening
reveal. The first game builds the native backend on macOS or Linux and caches
it for later games. On machines without the build tools, the game uses PyTorch
and shows the reason. [Compiler requirements](native_backend/README.md)

The AI plays as soon as it finishes thinking. Use **←** and **→** to review
moves while the game continues, **L** to return to the live board, and
**Space** to pause or resume. Each new game gets a random seed. To repeat a
deal, enter the seed from the table header on the setup screen.
[Game rules](RULES.md) · [Controls and model results](docs/interactive.md)

## Train and test

```sh
uv sync --locked --group dev
uv run python distributed_main.py --config configs/smoke.toml --allow-dirty
uv run pytest
```

The smoke recipe plays two games, fits the model and saves a checkpoint and
replay under `.runs/`. Use a clean commit for a recorded research run.

To compare what checkpoints do on the same boards, run the
[behavior probes](docs/behavior-probes.md). They cover pair building and abandonment,
opening flips, score sensitivity, and which drawn cards a model keeps.

## Repository map

- [Hosted game for friends](web/README.md) covers the browser table, CP13 opponent, standings, backups, and deployment.
- `src/skyjo/engine/` owns rules and legal moves. `search/` chooses actions and
  `simulation/` plays complete games. [Search strategies](docs/search-strategies.md)
- `src/skyjo/learning/` builds targets, stores replay and fits models.
  `experiments/` runs training and checkpoint comparisons. [Experiment index](docs/experiment-index/README.md) · [Commands](docs/experiments.md#common-experiment-tasks) · [Recipes](configs/)
- `native_backend/` holds the C++ implementation and its Python adapters.
  `src/skyjo2/` is the separate prototype.
