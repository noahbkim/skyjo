# Skyjo CPU self-play backend and throughput experiments

This backend is maintained in Skyjo's `native_backend/` directory. It was developed
in an independent repository on `experiment/selfplay-throughput` and hardened on
`refactor/native-backend`; its original history is retained by the subtree merge.
See [BACKEND.md](BACKEND.md) for checked interfaces, extension guidance and tests,
and [MAINTENANCE.md](MAINTENANCE.md) for the refactor's measured results.
`reference/` is a byte-for-byte snapshot of the Skyjo working files at the start
of the throughput experiment, including the then-uncommitted changes. It is the
versioned compatibility oracle, not a second development tree; make reference
changes deliberately using the workflow in [BACKEND.md](BACKEND.md).
`source-manifest.json` records
the source revision, initial working-tree status, and 213 file hashes.

The implementation generates complete games and real training arrays. It keeps
the existing checkpoints, observation layout, sampled-chance PUCT, current-mixture
backup, symmetry groups, Dirichlet noise, round-boundary bootstrapping, winner
targets, and observed round auxiliary targets. The benchmark does not reduce
search budgets or substitute random/constant neural predictions.

## Run locally

From the Skyjo repository root, build and test in the backend's own environment:

```sh
cd native_backend
uv sync --group dev --extra continuation
export PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SKYJO_SOURCE="$PWD/reference/src"
export PYTHONPATH="$SKYJO_SOURCE"

uv run python build.py
# Commit local changes (including a newly generated uv.lock) before the full suite:
# its continuation tests exercise the launcher's clean-checkout requirement.
uv run pytest -q
uv run python bench.py --variant reference,native,native-traced,native-all \
  --games 16 --concurrency 16 --iterations 128 --repeats 2 \
  --output results/new-comparison.json --save-replay

# Each process owns its model, trees and game streams. Use a fresh output path.
uv run python generate.py --workers 4 --games 128 --games-per-task 32 \
  --concurrency 16 --iterations 128 --output results/new-generation
```

Use Python 3.12+. An existing environment with these dependencies can also run
the commands directly with its Python executable; the measurements reused the
local Skyjo environment. Run the main package and backend test suites in separate
processes: they intentionally import different Skyjo source trees. Root `pytest`
collects only the main package's `tests/`; backend `pytest` collects this project's
`tests/`, not the frozen reference suite. To use another reviewed Skyjo revision,
set both `SKYJO_SOURCE` and `PYTHONPATH` to its absolute `src` path.

The native extension uses the
pybind11 headers bundled with PyTorch. macOS needs the command-line compiler and
Accelerate; Linux needs a C++17 compiler plus CBLAS headers/library (for example,
`libopenblas-dev`). The Linux build route is supplied but has not been measured
or verified on a cloud machine. No cloud resources were launched.

## Backends and scope

| Backend | Search | Inference |
|---|---|---|
| `reference` | Frozen current Python implementation | Existing eager PyTorch predictor |
| `native` | Compiled engine and search | Same eager PyTorch model |
| `native-traced` | Compiled engine and search | Frozen TorchScript graph, same weights |
| `native-all` | Compiled engine and search | Specialized C++/BLAS evaluator, same weights |

`native` is the conservative implementation comparison. `native-traced` is an
inference-dispatch ablation. `native-all` explores the higher throughput ceiling
and introduces ordinary floating-point differences; it is not bitwise identical
to PyTorch. Small prediction differences can alter search ties and eventually
whole trajectories. These are generation-speed results, not learning or strength
results.

The compiled search explicitly supports two players, sampled chance, PUCT at
root and interior, parent-value FPU, current-mixture backup, one boundary sample,
one tree, and visit-based action/target policies. Unsupported search settings
raise an error. Exact chance enumeration, Gumbel search, other valuations,
multiple replicas, custom boundary evaluators, randomized search caps, and
additional players are outside this prototype. The original reference remains
available for them. Specialized inference supports the three existing
equivariant architecture classes with actual one-hot engine observations.

## Implementation

`poc/native/state.hpp` stores a state as 92 small integers instead of padded one-hot
NumPy arrays. Its stable node arena keeps action statistics and chance outcomes
in indexed storage. Ordinary chance outcomes are keyed by their sampled card,
which uniquely determines the successor at that node. Selection, transitions,
symmetry grouping, backup and observation encoding stay inside C++. NumPy's
public bit-generator capsule supplies the original per-game random streams.
Deck recycling triggers the same symmetry retry with RNG restoration.

`poc/generation.py` maintains independent game slots, with one pending leaf per
tree and no virtual loss. Slots refill as games finish. The existing recorder
still handles actual gameplay and histories; the compiled engine handles the
many simulated transitions inside search. Evaluation requests cross into Python
once per batch. `poc/native/model.hpp` evaluates the same attention, layer norms,
feed-forward layers and policy/value heads with BLAS and small native kernels.
Training remains ordinary PyTorch.

`poc/parallel.py` uses spawn-based workers with one Torch/BLAS thread each. A worker
holds a model and performs both search and inference. Games have stable global
indices and separate RNG streams. Workers write replay shards locally and return
small manifests, avoiding serialization of Python tree/history objects between
processes. Tasks are fixed by game index, independently of worker scheduling.

Each `.npz` shard contains `spatial`, `nonspatial`, `mask`, `policy`, `value`,
`round_score`, `round_raw_score`, `round_doubled`, `game_id`, and `action`.
Targets are built by the unchanged reference `build_training_batch`, including
its final policy symmetrization and seat rotation. These are standalone shards,
not an automatic mutation of a live run's replay buffer or checkpoint.

## Evidence and reproduction

See [RESULTS.md](RESULTS.md) for the measured comparisons and their limitations.
Raw timings, prediction errors, fixed-root policies and replay digests are in
`results/`. Large replay shards, compiled binaries and raw profiler data are
local ignored artifacts; benchmark JSON/text and checkpoint inputs are retained
in Git. The supplied scripts regenerate the large artifacts.

- `profile_baseline.py`: cProfile of four complete reference games, 128 traversals.
- `bench.py`: complete-game generation, reference target construction, optional
  uncompressed NPZ write. Warmup/model preparation are outside steady timing;
  preparation is reported separately where applicable.
- `bench_positions.py`: identical recorded roots, paired search seeds, reversed
  timing order at 32/128/512 traversals. Requires the saved reference replay from
  `results/main-128.0.reference.npz`.
- `diagnose_inference.py`: eager/frozen/native output agreement and inference
  batch-size sweep. Requires `results/smoke.0.native.npz`.
- `generate.py`: actual process scaling, with startup, warmup, shard writes and
  process shutdown included in the reported wall time.

The initial smoke corpus can be regenerated with `bench.py --variant native
--games 4 --concurrency 4 --iterations 32 --output results/smoke.json --save-replay`.
The main fixed-root corpus uses `bench.py --variant reference --games 16
--concurrency 16 --iterations 128 --output results/main-128.json --save-replay`.
Use separate output filenames when preserving the original evidence.

## Why parameter count did not predict speed

The small model repeatedly applies its shared weights to many tokens: the
three card-attention blocks each process 40 tokens per two-player observation,
then board attention processes eight tokens. Each search decision evaluates
roughly one new state per traversal. Tiny weights do not remove tensor dispatch,
group-normalization work, state encoding or Python tree bookkeeping.

The profile showed substantial costs in both search and neural evaluation.
After compiling search, neural evaluation dominated, so reducing its overhead
was necessary for the larger gain. A useful local estimate is measured leaf
evaluations per second divided by the search budget, then adjusted for root
evaluations, terminal leaves and replay construction. Comparing parameter counts
directly with AlphaZero/MuZero hardware totals misses those costs.

The transferable design principle is compiled search plus batched evaluation.
DeepMind's [Mctx implementation](https://github.com/google-deepmind/mctx)
likewise makes search JIT-compilable and batch-oriented. This prototype keeps
Skyjo's current search semantics and targets CPU processes; it is not a port of
Mctx or a reproduction of published AlphaZero/MuZero throughput.

## Integration boundary

Compiled search and specialized inference are independent choices. The backend
now has explicit inference selection, checked model/search compatibility,
stale-build detection and differential/integration tests. The earlier revision
is already running the audited CP15 continuation described in
[CONTINUATION.md](CONTINUATION.md); this maintenance work does not change that run
or the original Skyjo source. Model-strength conclusions and Linux/cloud
validation remain separate from throughput/correctness evidence.
