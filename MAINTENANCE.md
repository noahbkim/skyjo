# Native backend maintenance — November 22, 2026

This work makes the existing accelerator safer to extend while retaining its
search/training behavior. It is isolated on `refactor/native-backend` in
`/Users/urolyi1/repos/skyjo/.runs/native-backend-maintenance`, based on prototype
revision `7c2f3e6fc927a71f985275db82cd512ed98f4443`. The live continuation is still
using that earlier revision. All 116 files fingerprinted by its plan were
checked and unchanged. Original production and frozen experiment sources were
not edited.

## Changes and reproduced failures

- Split the dense native implementation into random-stream, state/rule, search,
  batch-boundary and model components, with consistent C++ formatting. Split
  neural evaluation into named feature/head stages without changing arithmetic.
- Reproduced an empty-slot result **segmentation fault** in an isolated process;
  it now raises a Python exception. Pending slots cannot be removed/replaced.
- Reproduced acceptance of transposed predictions and invalid packed fields.
  Array dimensions, field ranges and complete prediction payloads are checked
  before consuming a pending batch; invalid predictions can be corrected.
- Reproduced silent divergence after changing LayerNorm epsilon, and an ignored
  supplied action mask (up to 0.846 policy error on the regression corpus).
  Export now checks source compatibility, module/layer settings and every weight
  shape, and verifies its first real batch against PyTorch. Native policy
  normalization honors the supplied mask. The live run uses standard engine
  masks, so this last bug did not affect its existing inference path.
- Added explicit `torch`, `native` and diagnostic `traced` inference selection.
  New model experiments can use compiled search with PyTorch. Auxiliary heads,
  losses, replay, Adam and continuation logic remain in the Python reference.
- Unknown search options and unreviewed reference-source changes fail with an
  explanation. A source fingerprint rejects stale compiled binaries. NumPy's
  public bit-generator header replaces the manually duplicated ABI structure.
- Training/evaluation record their selected inference backend. Runner patches
  are scoped to a launch and restored afterward. All existing entrypoints were
  migrated to the explicit inference API, and run fingerprints include the new
  header directory and compatibility manifest.

The eleven original failure cases (nine native-boundary cases and two model
cases) failed against the prototype before the fixes. Their regression tests now
pass. See [BACKEND.md](BACKEND.md) for the extension workflow and limitations.

## Full-game throughput against the prototype

One CPU thread, four concurrent games, the retained 99,484-parameter rich-board
checkpoint, 128 traversals, T.25/noise.25. Two four-game seed sets (20261122 and
20261123). Order was prototype → maintained, then maintained → prototype, in
separate fresh processes. Other training continued on the machine throughout.

| Revision | Games | Positions | Generation time | Positions/s | Including replay targets |
|---|---:|---:|---:|---:|---:|
| Prototype `7c2f3e6` | 8 | 2,918 | 29.612 s | 98.54 | 30.003 s |
| Maintained backend | 8 | 2,918 | 30.398 s | 95.99 | 30.802 s |

Generation time increased **2.66%**. Both seed sets produced identical replay
SHA-256 hashes, final scores, evaluation counts and batch counts. This comparison
includes 374,166 evaluated states per revision. It supports preserving nearly
all of the prototype's throughput; it is not a precise estimate of overhead on
an otherwise idle machine or a long production run.

Startup/warmup is excluded from steady timing. The new first-use PyTorch
verification took 0.66–0.80 seconds in these fresh processes. Peak process RSS
was 281.4 MiB versus 226.1 MiB. These startup/memory costs are a tradeoff of keeping
an independent numerical check. The earlier preliminary comparison showed about
5% time overhead; contention and the final code changed between those probes.

Raw final records and aggregate checks:
[results/maintenance-paired/](results/maintenance-paired/).
The preliminary records remain in `results/maintenance-baseline.json` and
`results/maintenance-after.json`; those are not measurements of the final code.

Reproduce each seed in each checkout using the same checkpoint/environment:

```sh
python bench.py --checkpoint inputs/rich-checkpoint.pth --variant native-all \
  --games 4 --concurrency 4 --iterations 128 --seed 20261122 --repeats 1 \
  --output results/new-maintenance-comparison.json
```

## Actual checkpoint/search512 audit

The existing `audit_native_resume.py search-audit` was rerun with the CP15
continuation configuration, 32 fixed replay roots per condition, batch 16 and
one CPU thread. It also compared inference on 2,048 replay positions per model.

| Condition | Python search + PyTorch | Native search + PyTorch | Native search + native inference | Speedup over Python |
|---|---:|---:|---:|---:|
| CP15, noise .25 | 10.368 s | 6.092 s | 1.256 s | 8.25× |
| CP15, no noise | 10.615 s | 5.624 s | 1.256 s | 8.45× |
| Historical CP29, no noise | 6.611 s | 1.664 s | 0.837 s | 7.90× |

Native search with PyTorch matched **96/96 reference training policies exactly**.
Specialized inference matched **96/96 greedy actions and 89/96 full policies**.
Maximum output errors were below 8.35e-7. The largest search-policy total
variation was .03125. Small float32 prediction differences can change PUCT ties;
specialized inference is not bitwise equivalent to PyTorch. This is the same
qualified equivalence contract used by the existing continuation, not evidence
of improved model strength.

Raw audit: [results/maintenance-search512.json](results/maintenance-search512.json).
The ignored `runs/maintenance-audit/config.toml` is a copy of the active run's
configuration, with outputs isolated here. The reusable command is:

```sh
python audit_native_resume.py search-audit runs/maintenance-audit \
  /path/to/historical-CP29.pth --count 32
```

## Verification and remaining scope

The test suite now covers 66 cases: differential engine/search/RNG behavior,
round/deck boundaries, all three supported model families and both policy
normalizations, export and array failures, stale builds/source changes, actual
two-model faceoffs in serial/spawn execution, and real generation/fit/full-state
resume with both inference backends. The training tests verify model, Adam
moments, RNGs, replay and continuation counters. Faceoff tests preserve swapped
seats and caller RNG state. Torch/BLAS threads and actual worker counts were
limited to one during verification. Ruff and clang-format checks pass.

No long run was restarted or migrated to this branch. There is no new strength
claim, Linux/cloud result or cross-platform CI result. The specialized evaluator
still needs deliberate work for a new architecture; PyTorch inference keeps
model development independent of that work. Rule/search/observation changes must
update and revalidate their native counterparts before those features are
enabled with compiled search.
