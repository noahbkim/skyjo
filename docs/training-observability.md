# Training monitoring

Routine validation is opt-in. `configs/observed-training.toml` shows the settings;
its parent is the baseline recipe. To monitor another recipe, make an extending
configuration with these logging/validation tables and leave its training,
self-play, replay, and search parameters unchanged. No external checkpoint is
needed: opponents come exclusively from the run's own training lineage.

Each completed iteration is saved before validation. Policy-only and value-only
faceoffs compare it against exactly one and five iterations earlier, where those
snapshots exist. Each comparison uses 256 games (128 swapped-seat pairs), eight
workers, one thread each, and a fixed evaluation seed panel independent of
training. Routine policy play samples at temperature 1. Every five iterations,
an additional greedy policy matchup uses the same games, seeds, and opponents.
`policy_temperature` controls the routine temperature;
`greedy_policy_interval` controls the extra greedy cadence (zero disables it).
No extra greedy match is added when the routine temperature is already zero.
The cadence uses absolute checkpoint iterations, including on continuation.
Value play evaluates every legal action one
engine action ahead, enumerates ordinary chance, and samples ten round endings.
It does not use a boundary teacher. Full-game searched faceoffs remain manual.

The fixed seeds reduce comparison noise across iterations; they are a monitoring
panel, not a fresh final tournament. Intervals resample complete seat pairs
10,000 times. They are exploratory, with no multiple-comparison correction.
Relative win rates are kept separate by lag, never added into cumulative Elo or
used to automatically select checkpoints. An unavailable exact checkpoint is
reported as skipped; changed checkpoint bytes fail that comparison.

Sampled and greedy policy results are separate series. Greedy play can repeatedly
replace visible cards and trigger no-progress endings, so its relative strength
can differ sharply from sampled play. Neither protocol alone establishes searched
strength. Each comparison records temperature, round counts, no-progress ending
rate, and separate candidate/opponent doubling rates. These rates weight rounds
equally; unknown end triggers are excluded from the no-progress denominator.
Doubling uses engine multiplier flags, including when the raw score is zero or
negative. Counts are retained per game as well as aggregated in the summary.
Temperature and cadence are part of the persisted protocol/cache identity.

## What to inspect while running

- `logs/train.log`: phase transitions, roughly 10% generation/optimizer milestones
  separated by at least 60 seconds, compact validation results, losses, game
  behavior, replay exposure and phase costs.
- `status.json`: an atomically replaced snapshot of the current phase and iteration,
  last update, last work completion, counts, throughput, approximate phase ETA,
  wall-clock budget, last checkpoint, and validation status.
- `metrics/iterations.jsonl`: one compact summary per completed iteration, with
  comparable prediction/training deltas. A fresh run also records iteration zero.
- `trajectory.jsonl`: structured progress and evaluation events with artifact links.
- `metrics/validation`: protocol/source hashes, per-iteration summaries, full
  per-game comparisons, prediction metrics, and tactical decisions/root evidence.

Generation counts mean **returned tasks**, not all games finished inside workers.
Idle status updates preserve the last measured progress and rate; timestamps
separate reporting liveness from actual returned work. ETAs are withheld until
25% of work completes and describe the current phase only. Logs do not repeat
idle heartbeats. Sample/replay exposure is sampled positions divided by current
replay positions, not literal passes through unique examples.

## Prediction and tactical panels

The ten built-in concepts retain their existing configuration. Routine tactical
checks use the six annotated positions in `data/search-positions`, with policy,
value, and learned/uniform-prior searches at 32 and 512 iterations. Stochastic
modes use two seeds. Uniform priors apply throughout the tree over symmetry
groups. Reports include expected-action support, root priors/visits/values,
unvisited expected moves, and disagreements between visit-based selection and
highest estimated Q. Annotations are tactical hypotheses, not proven full-game
optima.

Prediction panels are optional local directories of `.npy` arrays. Both kinds
require `spatial_inputs`, `non_spatial_inputs`, `action_masks`, and per-position
`game_id`. Ordinary panels require current-player-ordered `value`; optional
`round_raw_score` (points divided by 144) and `round_doubled` labels enable their
metrics. Fixed-score panels require `target_points`: exact final raw points for
the opponent, index 1 in current-player ordering. Inputs are validated and hashed
before training; arrays are never inserted into replay.

Metrics weight games equally, then positions within each game. Reports contain
value Brier/log loss, weighted probability-bin calibration, raw-score MAE in
points and doubling BCE from logits. Missing heads/labels are explicitly not
applicable. Fixed-score MAE, RMSE and bias are separate. Archived ordinary
outcomes belong to their generating policy, so they are not deployment-policy
calibration. Once reused regularly, these datasets are monitoring data rather
than untouched final tests.

## Continuation and failures

Validation is synchronous between iterations; training workers are idle. All
validation time counts toward the wall-clock budget, and an admitted iteration
finishes its checks before the runner applies the stop-at-boundary rule. Model
and global RNG states, learner replay sampling, and Torch thread settings are
isolated from evaluations. There is no validation-driven optimizer or replay
change.

Checkpoints retain recent lineage references, and legacy continuations can use
their parent's own artifact catalog. Existing checkpoint-retention behavior is
unchanged; keep the required recent snapshots available. Successful jobs are
reused only when checkpoint, protocol, data, and source-code hashes match.
Interrupted/failed jobs are rerun; their partial per-game evidence remains clearly
incomplete. Resuming at a saved boundary can recover checks interrupted after
that save.

Explicit invalid configuration/data fails preflight. A runtime diagnostic
failure is recorded and logged, leaving the saved checkpoint intact and allowing
training to continue. The live validation status becomes degraded. User interrupts
and training failures still propagate. No HTML report or separate inspection
command is required.
