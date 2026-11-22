# Measured self-play throughput

The isolated prototype increased complete-game training-position throughput by
**8.17× for the 9,900-parameter checkpoint and 9.20× for the current
99,484-parameter checkpoint**, at 128 traversals per decision. Compiled search
with unchanged eager inference alone delivered **2.48×**, with identical replay
contents across the two full-game comparisons. Adding a frozen TorchScript
graph delivered **2.98×**, also with identical replay contents in these runs.

All figures below are measured locally on November 22, 2026. The original repo
and its frozen copy still match all **213 initial file hashes**; original HEAD
and Git status are unchanged. See [integrity audit](results/integrity.json).

![Measured throughput](results/throughput.png)

## Complete games and training data

Apple M1 Pro, 10 CPU cores, 32 GiB RAM, macOS arm64; Python 3.12.7,
PyTorch 2.5.1, NumPy 2.1.3. One CPU thread per benchmark process. Timing includes
complete game generation, the unchanged reference training-target builder,
and writing uncompressed replay arrays. Model loading/warmup is excluded;
graph preparation was separately measured. No GPU, reduced search budget,
approximate game simulator, or replacement learned model is used.

Aggregate rate is total positions divided by total elapsed seconds, not the
arithmetic mean of rates. Two seeds, 20261122 and 20261123:

| Parameters | Backend | Games | Positions | Seconds | Positions/s | Wall gain | CPU-time gain |
|---:|---|---:|---:|---:|---:|---:|---:|
| 9,900 | Current reference | 32 | 12,818 | 559.94 | 22.89 | 1.00× | 1.00× |
| 9,900 | Native search, eager model | 32 | 12,818 | 225.48 | 56.85 | **2.48×** | 2.42× |
| 9,900 | Native search, frozen graph | 32 | 12,818 | 188.19 | 68.11 | **2.98×** | 2.87× |
| 9,900 | Native search and evaluator | 32 | 14,286 | 76.37 | 187.06 | **8.17×** | 7.68× |
| 99,484 | Current reference | 16 | 6,456 | 631.07 | 10.23 | 1.00× | 1.00× |
| 99,484 | Native search and evaluator | 16 | 6,278 | 66.68 | 94.15 | **9.20×** | 9.00× |

The small-model runs used 16 concurrent game slots, 16 games per repeat. The
larger model used eight slots and eight games per repeat. Slots drain near task
completion, so actual evaluation batches were smaller than these caps. The
larger checkpoint is completed CP15 from the current repaired run; its source,
hash and the older small checkpoint's provenance are in
[inputs/manifest.json](inputs/manifest.json).

Native inference changes rounding, so game lengths differ. Measured complete
games per second improved **7.33×** for the small model and **9.46×** for the
larger model. Position throughput is the more useful replay-generation measure;
the fixed-work comparison below removes the game-length issue.

The user confirmed that training was running concurrently on this machine.
Existing experiment workers remained active. Their CPU use increased during
the measurements, and some benchmark jobs overlapped. These are shared-machine
measurements, not controlled idle-machine capacity estimates. Small-model
reference rates ranged 19.7–27.5 positions/s and specialized rates 175.1–198.3;
larger-model ranges were 8.8–12.2 and 93.4–94.9. CPU-time gains help separate
scheduling delays but cannot eliminate effects of frequency, caches, memory
bandwidth or core placement. Two repeats do not support precise confidence
intervals; the observed speedups need a controlled idle-machine comparison
before being treated as capacity estimates.

The reference/native/frozen small-model sweep used reversed timing order on
the second repeat. Its specialized runs were measured separately with the same
game seeds. The larger-model reference/specialized comparison used reversed
order. Raw records: [small ablations](results/main-128.json),
[small specialized](results/native-all-128.json),
[current model](results/rich-128.json), [aggregate](results/summary.json).

## Equal search work

64 identical recorded roots, 16 concurrent searches, two paired search seeds
per root and reversed timing order. Both implementations keep the same search
budget and evaluator weights. The corpus is sampled from the small checkpoint's
reference self-play replay, rather than separately selected for each model.

| Parameters | Traversals/root | Reference traversals/s | Native traversals/s | Wall gain |
|---:|---:|---:|---:|---:|
| 9,900 | 32 | 2,925 | 17,416 | 5.95× |
| 9,900 | 128 | 2,951 | 20,682 | 7.01× |
| 9,900 | 512 | 2,692 | 19,161 | 7.12× |
| 99,484 | 32 | 1,836 | 12,586 | 6.86× |
| 99,484 | 128 | 1,696 | 13,624 | 8.03× |
| 99,484 | 512 | 1,627 | 13,706 | 8.43× |

These are fixed-root search timings, not full-game rates at 32 or 512 visits.
All 768 paired searches chose the same greedy action. Training policies matched
exactly in 756/768 cases, including every 32- and 128-traversal case. The twelve
differences occurred at 512 traversals. The largest policy total-variation
distance was 0.07422; mean distance within any 64-root comparison was at most
0.00116. See [positions.json](results/positions.json).

## Profiling and inference

The initial cProfile run generated four complete games and 1,536 positions with
the 9,900-parameter model, four slots and 128 traversals. It recorded about
129 million Python/native-call events. Selected cumulative entries were 52.36s
for the search generator, 20.52s for leaf traversal, 15.09s for expansion and
11.01s for backup; these are nested and must not be added. Attention forward
accounted for 28.31s and group policy normalization for 9.76s. Profiler overhead
is substantial: this run's elapsed time is not used in the speedup tables.
[Profile summary](results/baseline-profile.txt).

Once search was compiled, model evaluation dominated. In the first small-model
native/eager run, inference took 90.63 of 93.44 generation seconds. With the
specialized evaluator it took 35.96 of 38.43 seconds; native tree work took
1.06s. Further large gains now require faster model evaluation or a different
model/search workload, rather than more Python tree micro-optimizations.

An inference-only batch-16 sweep measured approximately 10,146 → 27,555 states/s
for the small model and 3,548 → 18,329 for the larger model. Larger batches did
not monotonically help; the larger native model was fastest at batch 16 in
this short sweep. These are short microbenchmarks, not generation rates.
[Inference evidence](results/inference.json).

Across 1,024 recorded observations per checkpoint, maximum native-vs-PyTorch
absolute errors were **1.08e-6 in value probabilities** and **4.92e-7 in policy
probabilities**. Frozen-graph outputs matched eager outputs exactly on this
audit. Native rounding differences can cross search tie thresholds and cause
later trajectory divergence, despite tiny single-evaluation errors. No playing
strength or training-quality equivalence has been established for native inference.

## Multiple processes

32 complete small-model games, 128 traversals/decision, fixed tasks of eight
games with eight active slots. Seed 20261124. Each process owns its model and
inference; only shard metadata returns to the parent. Wall timing includes
spawn, loading, warmup, target construction, NPZ writes and shutdown.

| Workers | Seconds | Positions/s | Gain vs one worker |
|---:|---:|---:|---:|
| 1 | 93.70 | 129.86 | 1.00× |
| 2 | 52.04 | 233.81 | 1.80× |
| 4 | 32.15 | 378.53 | 2.91× |

All worker counts generated the same 12,168 positions and **identical hashes
for all four replay shards**. Task CPU time was essentially constant:
79.86/79.84/80.09 seconds. Existing experiments competed for CPU, and this is
only one scaling sweep. It does not establish cloud scaling or predict an
idle machine's throughput. The scaling workload has different seeds/task sizes
from the full-game comparison; compare scaling rows with each other.
[1-worker manifest](results/scaling-1/manifest.json),
[2-worker manifest](results/scaling-2/manifest.json),
[4-worker manifest](results/scaling-4/manifest.json).

## Correctness and remaining scope

All **29 prototype tests pass**, including exact state/RNG comparison over twelve
complete engine games; five full recorded self-play games with slot refilling;
72 searches at 32/128/512 traversals; and explicit deck-recycling, symmetry-retry,
terminal/continuing boundary and no-progress cases. Search values are checked
within floating-point tolerance; visits, policies and RNG states match exactly
with the batch-independent test evaluator. Two 16-game real-network repeats
also produced byte-identical replay arrays between reference, native/eager and
native/frozen modes.

The 75 relevant reference tests were checked. Four initially failed to find
relative fixture paths from the outer project; rerunning their six-test module
from `reference/` passed. Ruff and the final native build pass. Saved replay
audits verify finite normalized legal policies, legal selected actions and
consistent full-game winner labels. [Validation](results/validation.json),
[replay audit](results/replay-audit.json).

This remains an isolated, opt-in two-player sampled-PUCT proof of concept.
Unsupported search configurations fail explicitly. CPU/cloud portability and
specialized-evaluator learning quality remain untested. The original experiment
code has not been integrated with this backend. Reproduction commands and the
integration boundary are in [README.md](README.md).
