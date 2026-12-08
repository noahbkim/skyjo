# Experiments and findings

Use [example configurations](../configs/) and CLI `--help` for execution details.
Keep new findings and JSON evidence beside the local run under `.runs/`.

## Common experiment tasks

Run these commands from the repository root with `uv run python`. Use the
recorded artifacts as inputs when answering questions about an existing run.

| Task | Command | What you get |
| --- | --- | --- |
| Find recently updated runs | `report_experiments.py status --limit 5` | Recorded state, stage, progress, and source file |
| Check a particular experiment | `report_experiments.py status RUN_DIR --json` | A small JSON record for each selected run |
| Review fitting and throughput | `report_training.py RUN_DIR` | Recent iterations from the training trajectory |
| Summarize a saved matchup | `report_experiments.py match RUN_DIR/comparison.json` | Wins, ties, score margin, and a paired win-credit interval |
| Play a new matchup | `run_checkpoint_comparison.py --control A.pth --variant B.pth` | Swapped-seat games and a comparison report |
| Compare fits on fixed replay | `run_offline_comparison.py --dataset DATASET --config A.toml --config B.toml` | Game-disjoint validation metrics for each fit |

`status` looks for receipts in the direct children of `.runs/` and orders them
by file modification time. Pass a nested run directory or its status file
directly for a particular stage. The state and timestamp describe what the
writer last recorded. Use the source file for details.

For a matchup saved in blocks, select one contestant pair and one search
protocol. For example, one fit seed of the local CP13 study can be analyzed
from the four completed files in its directory.

```sh
blocks=.runs/cp13-vs-full-aux-20261206/matches/s1
uv run python report_experiments.py match "$blocks"/block-*.json --json
```

The report uses 10,000 bootstrap draws of whole seat-swapped deals for its
95% intervals. Set `--seed` to reproduce a particular draw sequence. Ties earn
half credit. A positive control-minus-variant score margin favors the variant.
When round counts are available, the per-round estimate and each bootstrap draw
divide total score difference by total rounds. Both commands read local files
and write their result to stdout. Python callers can import
`collect_status` from `skyjo.analytics.experiment_status` and `summarize_reports`
from `skyjo.analytics.match_reports`.

For a new experiment, put the changed settings in a local recipe, reuse the
generation or comparison command, then pass its saved output to the reporting
command. Keep the experiment question, selected input paths, and interpretation
beside the run. When another run needs the same calculation, put it in an
importable module and check it against a saved result from the first run.

## Shared and local configurations

Commit portable recipes and controlled comparisons in `configs/`. Keep personal
artifact paths, machine tuning, and one-off runs in ignored `configs/local/`.
For a self-play run, create `configs/local/baseline.toml`:

```toml
extends = "../baseline.toml"

[execution]
workers = 8
```

Pass that file to `distributed_main.py --config`. Inherited files and artifact
paths resolve relative to the file declaring them. Run records preserve the
settings and source configs, including local overrides. Promote reusable changes
back into the shared recipe.

New runs use a group-normalized policy and group-level root exploration noise.
To reproduce the old policy parameterization and noise distribution, set:

```toml
[model]
policy_normalization = "actions" # default: "groups"

[search]
group_root_noise = false # default: true
```

Both settings are recorded in resolved run configurations. The model option
controls training and inference together; it is not a uniform-prior override.
Search still learns and uses nonuniform group probabilities. Targets retain the
existing per-action representation, dividing each group's mass among its members.
The offline CLI accepts `--policy-normalization groups` or `actions`; omitted,
it uses groups for new training and preserves the checkpoint mode on exact resume.
Old checkpoints without the field load as actions. An online continuation adopts
the new run's settings, so specify actions explicitly to retain the old mode.
See [policy normalization](architecture.md#boundaries-that-matter) for the math.

## Make comparisons interpretable

Before an expensive run, state the question, control, changed factor, budget,
primary measurement, and stopping rule. Generated games, optimizer updates,
sampled positions, search visits, and elapsed time are different budgets.

- **Playing strength:** freeze checkpoints and pair both seats for each seed.
  Report win credit (including shared ties) and score margin; positive
  control-minus-variant margin favors the variant. State each contestant's
  inference settings, since equal weights do not imply equal compute.
- **Learning quality:** split by complete game, pair initialization and sampling
  seeds, select on validation, and reserve the test set. Self-play losses and
  scores come from a changing distribution and cannot establish strength alone.
- **Uncertainty:** resample whole games or two-seat seed pairs, not correlated
  positions. Intervals conditional on fitted checkpoints do not capture variation
  across training seeds. Inconclusive results do not establish equivalence.
- **Performance:** fix positions, weights, workload, hardware, threads, and warmup;
  alternate paired timings and keep diagnostics outside timed work. Speed and
  playing strength require separate evidence.

Distinguish exploratory selection from confirmation. A failed or interrupted run
supports claims only about its completed measurements.

## Continuation and recording

Follow a new run with `tail -f <run-directory>/activity.log`. The trainer writes
game statistics after self-play, loss metrics after fitting, and tactical checks
after validation. During generation it reports an ETA after five minutes and
then hourly. For a multi-stage experiment, pass the same `--activity-log PATH`
to the training and checkpoint-comparison commands. The warm-start recipe does
this automatically and writes all stages to its experiment directory.

To fit a fresh model on existing replay before self-play, set
`replay.initial_dataset` and `training.prefit_steps`. The CP37 comparison
requires a built [native backend](../native_backend/README.md) and the archived
teacher checkpoint, replay, resolved config and hash receipt. Run
`uv run python run_warm_start.py plan` to inspect the inputs and budget.

For a weights-only restart, set `bootstrap_checkpoint` instead of
`initial_checkpoint`. This copies compatible model weights, permits changing
policy normalization, and starts with fresh replay, Adam state, RNGs and counters.
It rejects an initial replay dataset or simultaneous continuation checkpoint.
The initial saved checkpoint records the source hash and source progress.
Set the search budget, games per iteration, workers and time cap in a local
configuration extending `configs/baseline.toml`. Time caps are soft: finishing
an active iteration can produce substantial overrun, recorded in the results.

Optional randomized self-play caps use `selfplay.fast_search_iterations` and
`selfplay.full_search_probability` together. `search.iterations` remains the full
cap. A per-game independent RNG selects each decision's cap. Fast searches disable
root noise, act greedily, and contribute no training rows; full searches keep the
configured exploration and targets. All played decisions remain in game histories,
and retained rows receive the actual final game outcome and round auxiliaries.
Replay ratio counts retained rows, not all played moves. Metrics distinguish
`generation/positions`, `generation/training_positions`, and `generation/fast_positions`.
Defaults disable randomization. Both new settings must be supplied to enable it.

For example, this optional schedule retains about one quarter of decisions:

```toml
[selfplay]
fast_search_iterations = 16
full_search_probability = 0.25

[search]
iterations = 128
```

Its expected cap is 44 traversals per decision, not 32. Size replay and optimizer
exposure using retained positions; a larger game count alone need not provide
more training signal. This capability is experimental: the initial pilot did not
establish a strength benefit. See the [closed investigation](findings/search-budget.md).

Offline exact resume requires matching learning/data settings; `--steps` is the
cumulative update target. Online continuation creates a new run from a parent
checkpoint and replay, permits compatible setting changes, and counts additional
iterations. The [continuation template](../configs/continuation.toml) requires
explicit parent artifacts.

Use structured results rather than terminal logs. Check status, actual budgets,
artifact hashes, and execution revision before interpreting a comparison. A dirty
Git revision alone cannot reconstruct the executed source.

Use `uv run python report_training.py RUN_DIR` for recent throughput, fit losses
and the latest matched baseline. Add `--output DIR` to save the full JSON history.
For older runs
that predate direct activity logging, `watch_training.py RUN_DIR --follow`
can reconstruct the journal from their published artifacts.

## Findings

- [Score learning](findings/score-learning.md)
- [Training progress and replay](findings/training-progress.md)
- [Search budget](findings/search-budget.md)
- [MCTS mixture backups](findings/mcts-mixture-backups.md)
- [Round-boundary evaluation](findings/boundary-evaluation.md)
- [Symmetric action grouping](findings/symmetry.md)
- [Architecture performance](findings/architecture-performance.md)
- [Search throughput and performance PoCs](findings/search-performance.md)

These notes include negative and inconclusive results. Their evidence summaries
preserve historical source references and provenance gaps; local run paths are
identifiers, not required files for a fresh checkout.
