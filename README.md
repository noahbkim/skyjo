# Skyjo

Play Skyjo, train a neural player through self-play, or compare checkpoints.
The terminal game uses C++ search and inference on CPU when available.
The default trainer uses Python search and PyTorch. [Native setup](native_backend/README.md)

## Play against the AI

From the repository root, launch the terminal game with uv. It sets up Python 3.12
and the game dependencies on the first run. [Install uv](https://docs.astral.sh/uv/)

```sh
uv run --locked --no-dev skyjo play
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

## Train a model and compare checkpoints

Run `uv run skyjo --help` for all five commands. The following example
uses a clean Git checkout and an empty `.runs/demo/` directory. The smoke
recipe plays two games, fits the model and saves its initial and final
weights. Compare them on the same deal with the seats swapped.

```sh
uv sync --locked --group dev
uv run skyjo train --config configs/smoke.toml --runs-dir .runs/demo
uv run skyjo compare \
  --control .runs/demo/*/checkpoints/checkpoint_000000.pth \
  --variant .runs/demo/*/checkpoints/checkpoint_000001.pth \
  --iterations 1 --seed-count 1 --runs-dir .runs/demo
uv run skyjo status --root .runs/demo --json
uv run skyjo match .runs/demo/*/comparison.json
```

This checks the pipeline. One deal gives too little evidence to judge
playing strength. For larger runs, pass exact checkpoint paths and increase
`--seed-count` and `--iterations`. The comparison saves each game and its
training targets alongside the report. Use `--no-capture-training` to skip
the replay. [Experiment commands](docs/experiments.md#common-experiment-tasks)
· [Behavior probes](docs/behavior-probes.md)

Training and comparison record the Git revision and `uv.lock` from the
checkout that provided the code. Use `--allow-dirty` for development runs.
Play and reporting also work from an installed package.

Run `uv run pytest` for the Python suite. See the [native build and tests](native_backend/README.md)
and [web tests](web/README.md) for the optional components.

## Repository map

Start with the [CLI](src/skyjo/cli.py) to trace a command or the [architecture guide](docs/architecture.md) to understand how the layers fit together.

- [Hosted game for friends](web/README.md) covers the browser table, CP13 opponent, standings, backups, and deployment.
- `src/skyjo/engine/` owns rules and legal moves. `search/` chooses actions and
  `simulation/` plays complete games. [Search strategies](docs/search-strategies.md)
- `src/skyjo/learning/` builds targets, stores replay and fits models.
  `experiments/` runs training and checkpoint comparisons. [Experiment index](docs/experiment-index/README.md) · [Commands](docs/experiments.md#common-experiment-tasks) · [Recipes](configs/)
- `native_backend/` holds the C++ implementation and its Python adapters.
  `src/skyjo2/` is the separate prototype.
