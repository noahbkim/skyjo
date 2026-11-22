# Maintaining the native backend

The Python Skyjo implementation is the authority for rules, observations,
training targets, models, replay and checkpointing. This backend accelerates a
specific search contract and optionally a specific model family. Training does
not use native gradients or a second optimizer implementation.

The maintained code lives in `native_backend/` in the main Skyjo repository,
imported with history from `refactor/native-backend` at `331951d`. The ongoing
CP15 continuation remains pinned to the earlier revision
`7c2f3e6fc927a71f985275db82cd512ed98f4443` in its original checkout. Do not rebuild or
edit a checkout used by a running experiment. Run fingerprints include the
compiled binary, Python modules, native headers and reference contract.

## Ownership and interfaces

| Responsibility | Implementation |
|---|---|
| NumPy random stream access | `poc/native/random.hpp`, using NumPy's public header |
| Compact state, rules, encoding and symmetry | `poc/native/state.hpp` |
| Sampled-chance PUCT, backups and round boundaries | `poc/native/search.hpp` |
| Pending requests, slots and checked array boundary | `poc/native/batch.hpp` |
| Optional BLAS model kernels | `poc/native/model.hpp` |
| Python exports | `poc/native.cpp` |
| Supported search settings | `poc/search.py` |
| Model export and explicit inference selection | `poc/model_export.py`, `poc/inference.py` |
| Game recording and per-game RNG ownership | `poc/generation.py`, `poc/matches.py` |
| Frozen learner/evaluation adapters | `poc/training.py`, `poc/evaluation.py` |

Headers are compiled together, so this split does not introduce an extra call
boundary per traversal. The `poc` import name is retained to keep existing
benchmark and continuation entrypoints usable. Date-specific continuation
orchestration is documented in [CONTINUATION.md](CONTINUATION.md); it is not the
general backend API.

Native observations are C-contiguous float32 arrays: spatial `(B,2,3,4,17)`,
nonspatial `(B,69)`, and binary action masks `(B,28)`. Spatial cards must be
one-hot. Predictions are normalized probabilities: values `(B,2)` in
**current-player order**, policies `(B,28)` in action order. The tree converts
values to fixed-seat order internally. A faceoff sends every leaf to the model
of the **root actor**, even when the leaf belongs to the other player.

Packed external states contain 92 int16 fields: game `[0:50]`, board card indices
`[50:74]`, deck `[74:89]`, then turn/countdown/pending-card. Python rejects lossy
packing; C++ checks dimensions, card ranges, phase/top-card flags and counters.
These boundary checks supplement the reference rule tests; they are not a full
physical-card-conservation proof for arbitrary supplied states.

## Selecting inference

```python
from poc.inference import Inference

# New architecture experiments need no specialized kernels.
predict = Inference(cpu_model, backend="torch")

# Fastest path for the reviewed equivariant models.
predict = Inference(cpu_model, backend="native")
```

Both callables plug into `generate` or `play_jobs`. Native inference owns a
weight snapshot: construct a new evaluator after each weight update. Training
workers already do this for each generation task. Auxiliary heads are excluded
from the exported policy/value weights and remain ordinary PyTorch code.

`run_native_training.py ... --inference-backend torch` selects PyTorch inference
with compiled search; the default remains `native`. The choice is written to
`backend-selection.json` and worker logs. The direct `play_games_locally` and
`evaluate_checkpoints` APIs also accept `inference_backend`. Evaluation records
include the selection. Worker selection is an explicit picklable argument,
not an inherited process-global setting. Runner patches are scoped to a launch
and restored on exit, including errors.

There is no silent fallback. Unsupported models receive an error directing the
caller to PyTorch. `traced` remains an explicit benchmarking option, not a
general replacement for arbitrary model control flow.

## Batch lifecycle

1. `make_batch(slots, config, iterations)` checks the supported search contract.
2. `set(slot, packed_state, generator)` installs a live root and its search RNG.
3. `advance()` produces at most one pending leaf per tree. `pending_slots()`
   identifies the rows. Submit predictions in that order.
4. `submit(values, policies)` validates the entire payload before consuming any
   row. Bad shapes, NaNs, invalid probabilities and illegal policy mass raise.
5. `done()` identifies finished slots. `result(slot)` is available only for an
   occupied, finished slot. Refill or remove slots after submission.

While predictions are pending, `set`, `remove` and another `advance` raise.
Validation failures leave the pending requests available for correction.
Unexpected internal search failures should abort the worker, not be retried by
continuing a partially advanced batch. No tree uses virtual visits; a traversal
is backed up before its next selection.

## Adding an experiment

| Change | Required native work |
|---|---|
| New loss, replay target or auxiliary head | Usually none: keep it in the Python learner/recorder |
| New model with the same observation/value/policy interface | Select `torch`; optionally add specialized kernels later |
| Width/head count within a supported model family | Export schema and differential inference tests already cover configurable dimensions |
| New rule, observation feature, search strategy or boundary evaluator | Change the reference first; extend the corresponding native component and differential tests before enabling it |

`native_options` classifies every `SearchConfig` field as implemented, required
to have a supported value, or inactive under those strategies. A newly added
field raises until classified, even when its default appears harmless. The C++
constructor also rejects unknown options instead of discarding them.

`reference_contract.json` records the exact reviewed rule/search/observation
and model source modules. A change to a covered module requires review before
native use. This is deliberately conservative: even a comment change requires
checking the diff and updating its digest. Model changes only block specialized
inference; they do not block compiled search with PyTorch. Do not refresh all
digests automatically to make a failed check disappear.

Specialized export additionally compares the actual module tree, layer settings
(including LayerNorm epsilon and activation types), CPU float32 weights and
every parameter shape against the supported family. Its first real batch is
checked against PyTorch with `atol=2e-6, rtol=2e-5`; the error and check time are
recorded on the evaluator. This is a startup guard, not a proof for every state.
Full differential tests and measured search comparisons remain necessary.

## Build and verification

Use a separate, idle checkout and the same environment as the target experiment:

```sh
cd native_backend  # from the Skyjo repository root
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python build.py
python -m pytest -q
ruff check .
ruff format --check .
clang-format --dry-run --Werror poc/native.cpp poc/native/*.hpp
```

The builder uses the active Python ABI, NumPy's public random header and Torch's
pybind11 headers. It replaces the binary only after successful compilation.
The loader rejects a binary whose embedded source digest differs from the
checkout. Rebuild after changing a native source/header. Floating-point
contraction remains disabled; do not add fast-math flags without redoing the
numerical and search audits.

The default test oracle is `reference/src`. To test against the repaired source
used by the ongoing experiment, set `SKYJO_SOURCE` to its absolute `src` path.
For standalone scripts, put the same path on `PYTHONPATH`. Tests use one Torch
thread, and training smoke tests use one CPU worker and tiny fits. PyTorch's
process/shared-memory facilities must be available for those integration tests.
Run this suite in its own process from `native_backend/`; root `pytest` exercises
the main Skyjo package separately. Do not combine the two suites in one Python
process, because their `skyjo` imports must resolve to their respective sources.
The continuation tests exercise the actual launcher's clean-checkout requirement;
commit source/configuration changes and any newly generated lockfile first.

Coverage includes full engine games and rare round/deck boundaries; exact tree
visits, training policies and RNGs; two-model seat routing; inference across all
three supported families and both policy normalizations; malformed API inputs;
and real training/resume with both native and PyTorch inference, including Adam,
RNG, replay and continuation counters. Reproduce a bug before fixing it, then
add the narrowest regression that protects the observable contract.

Compare throughput with fixed checkpoints/seeds/work counts and at least one
full-game/replay benchmark, recording contention and setup separately. Native
floating-point differences from PyTorch can change ties and trajectories;
bitwise equality with PyTorch is not promised. The maintenance comparison is
recorded in [MAINTENANCE.md](MAINTENANCE.md).

macOS/Accelerate is tested locally. Linux/CBLAS remains an unverified build path;
run the same correctness and throughput checks on the actual cloud CPU before
treating that deployment as validated. There is no cloud CI result in this work.
