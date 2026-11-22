# Native CP15 continuation

This experimental integration lives on `experiment/selfplay-throughput`. It
imports the repaired experiment's frozen Skyjo source without editing it.
`poc.training.install()` replaces the generation worker in the running process.
The existing runner still owns replay order/eviction, auxiliary targets,
optimizer updates, per-fit cosine learning rates, RNG restoration, counters,
checkpointing and round statistics. Each actor task exports the current model
weights to the native evaluator; no model survives across generation snapshots.

The authorized run is under `runs/cp15-native-20261122/`. Its `config.toml`
inherits the cancelled continuation's config. Only metadata and the run budget
differ: a soft **20 hours of training**, finishing the current iteration, with
no fixed iteration cap. The recipe remains 2,048 games/generation, search512, acting T.25,
noise.25, replay 4,194,304, ratio8, batch256, cosine .001→.0001, eight
single-thread actors, MPS learner. CP15 supplies the full model, Adam, saved
RNGs, replay sampling state, replay and counters. The estimate is about twelve
additional generations, reaching approximately CP27 and 55,296 cumulative games;
the actual final checkpoint depends on generation/fit time and local contention.
The overall training/evaluation target is 24 hours, not a hard termination limit.

`audit_native_resume.py` records input hashes, disk headroom, inference/search
comparisons and timing. `poc.continuation_audit` verifies the **actual saved
initial child checkpoint and replay arrays** before the first generation can
start. Only the existing per-fit optimizer LR reset is allowed. A disk-space
check precedes every replay save. All 11 cancelled-run replay arrays were
verified identical to CP15, then replaced with independent APFS copy-on-write
clones. Contents and paths are preserved; `storage.json` records the operation.

`resume_native.py launch ROOT PILOT` starts one caffeinated process group after
the audits pass and the implementation is committed. It writes commands, PIDs,
environment, code hashes and a 24-hour target to `launch.json` and `plan.json`.
The inner training recorder identifies the frozen learner source and its existing
dependency lock; the outer plan separately fingerprints the native implementation.
There is no automatic retry or restart. `sequence-status.json` reports the phase;
the three console logs and ordinary training `run.json`/`trajectory.jsonl` give
details. To cancel all work, send SIGTERM to the recorded **process group**.

After training, the unchanged cheap observer screens the restored CP15 and
every newly completed checkpoint against historical CP5 and each preceding checkpoint: 512
policy games at each T0/T1 and 256 enumerated-chance value games with ten sampled
round-boundary outcomes, per opponent. It runs separately from generation to
avoid CPU oversubscription. Fresh validation seeds are recorded in its protocol.

Full-search evaluation uses the native backend for both contestants, search512,
T0, noise0, common search settings and swapped seats. Separate per-seat search
RNGs follow the existing evaluation protocol. Every leaf is evaluated by its
root actor's model, even after a simulated turn change. Eight workers batch
sixteen games each. The first fixed round-robin supplies 128 games per match:
CP17 vs CP15, CP16 and historical CP29, plus every fourth checkpoint thereafter
and the final checkpoint versus the prior milestone, preceding checkpoint and
historical CP29. The final checkpoint also faces CP15. Duplicate matches are
removed. For a CP27 finish, this is thirteen matches / 1,664 full-search games.
`requested-summary.json` preserves that first result. With spare time, the same
fixed match list adds fresh 128-game blocks,
independent of results. The scheduler stops starting work when its conservative
projection no longer fits the 24-hour window, and finishes a started round-robin.
Cheap screens and the first full-search block finish even if the estimate
overshoots. Checkpoint selection and game allocation never depend on outcomes.

At the requested counts and again at completion, the previous paired-bootstrap
Bradley–Terry analysis is rerun with the new edges. Outputs include strength and
self-play plots plus direct paired-match summaries. The inherited analysis
code is preserved as `poc/strength_reference.py`; the inherited evaluation
summary/protocol code is `poc/evaluation_reference.py`.

Native inference preserves the model formulas and weights, with float32
rounding differences below 1e-6 in this CP15/CP29 audit. Trajectories are not
bitwise interchangeable. Native search with PyTorch evaluation matched all
288 audited search512 policies exactly; native inference kept all 288 greedy
choices, with 275 exact policy targets. Later trained weights are not yet
covered by a strength result. Combined historical rating plots explicitly mark
the backend change; cumulative hours cross an implementation discontinuity.

The original prototype benchmark is in `RESULTS.md`; the live continuation's
audit and timing records belong to its own run directory. Neither benchmark
speed nor self-play scores establish improved playing strength.

The current-checkpoint search512 audit measured 7.43–7.85× search throughput
versus the reference on the same 96 roots per condition. A real native generation
of 128 CP15 games produced 60,470 positions in 288.84 seconds with eight workers:
209.36 positions/sec, projecting about 77 minutes per 2,048-game generation,
before target construction, replay saves and optimization. The previous MPS fit
rate adds roughly 25–30 minutes per generation. The measured native full-search
CP15-versus-historical29 match took 269.59 seconds for 128 games. These are local
measurements, not guaranteed rates under changing contention or future weights.
About twenty hours of training plus roughly two hours of cheap screens and one
hour per thirteen-match faceoff cycle should approach the requested daily window.

The calibration match scored 53.1% CP15 win credit (paired 95% interval
44.5–60.9%) against historical29 on fresh seeds. It is an independent backend
sanity/timing sample, excluded from the combined trajectory fit. Its uncertainty
does not establish an improvement over the earlier 46.9% result on 64 games.
