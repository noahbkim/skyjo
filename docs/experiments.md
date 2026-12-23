# Experiments and findings

For previous results and open questions, start with the [experiment index](experiment-index/README.md).
Use [example configurations](../configs/) and CLI `--help` for execution details.
Keep the detailed report and JSON evidence beside the local run under `.runs/`.

For independent local generation, reusable teacher snapshots, and automatic
student fits, see [Continuous local self-play](continuous-selfplay.md).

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
| Test sensitivity to discard counts | `-m experiments.discard_validation.score CHECKPOINT OUTPUT.json [--grid] [--search]` | Policy and value across the [integer-count grid](../data/validation/discard-counts-v2/README.md) or the default [four-level panel](../data/validation/discard-counts-v1/README.md) |
| Score a checkpoint on exact held-out endgames | `-m experiments.endgame_validation.score CHECKPOINT OUTPUT.json [--visits N]` | Raw and searched full-game credit lost on [the frozen validation set](../data/validation/exact-endgames-v1/README.md), with 512 visits by default |
| Check round and game endings, clears and giveaways | `-m experiments.scenario_validation.score CHECKPOINT OUTPUT.json` | Policy accuracy, regret and response to threatened clears by rank on [reserved faceoff deals](../data/validation/scenarios-v1/README.md) |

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

## Recording a finding

Give each study one dated bullet on the matching [index topic](experiment-index/README.md). Use the checkpoint or recipe name and the question someone will search for. Keep the headline, finding, and source link on one line so a text search returns the whole answer. See the [CP15 baseline and teacher comparisons](experiment-index/auxiliaries.md#do-extra-targets-improve-playing-strength) for completed and stopped examples.

An open entry gives the comparator, planned endpoint, recorded stage, and links to the plan and available status receipt. A closed entry gives the measured result, sample size and uncertainty where applicable, and the takeaway or open question. Give the completed count for a stopped run. Index one-off diagnostics when writing up the measurement, even if they have no status file.

The existing run README or final report is the long version. Lead it with why the study was run and what it found, then link the protocol, measurements, and replay when available. The [project skill](../.agents/skills/record-skyjo-experiment/SKILL.md) covers milestone updates, background handoffs, and closing entries from verified results.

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

Full-game checkpoint comparisons with at least one search player save a reusable
training snapshot. Its path is in the report's `training_snapshot` field.
The default checkpoint comparison CLI writes `faceoff-replay/snapshot.json`
inside the run directory. Pass `--no-capture-training` to record scores only.
The suite and warm-start comparison runners write a separate replay beside each
match report. First-round comparisons and games between two policy-only players
produce score reports.

The history retains both players' moves and acting policies. Each search player's
turn contributes a training row with a separate policy target derived from root
visits at temperature one. A policy-only opponent's turns stay in the history
and are skipped when building training rows. The visit target is also
used when the player's usual target setting is legacy or completed-Q. The bank
records the original search settings and which checkpoint played each seat.
The win target uses the actual outcome, with half credit for ties. Keep both
seat-swapped games together when splitting by deal and use fresh deals to
evaluate later students. Combine competitive matchups and strong self-play
checkpoints into one frozen training set with the [replay pool command](continuous-selfplay.md#reuse-competitive-games-across-runs).

For a custom full-game face-off, pass a dedicated `capture_dir` to the Python
or native `evaluate_checkpoints` call and retain the returned `training_snapshot`
path. Use a separate directory for each matchup. The snapshot includes the game
histories for deriving later auxiliary labels.

Follow a new run with `tail -f <run-directory>/activity.log`. The trainer writes
game statistics after self-play, loss metrics after fitting, and tactical checks
after validation. During generation it reports an ETA after five minutes and
then hourly. For a multi-stage experiment, pass the same `--activity-log PATH`
to the training and checkpoint-comparison commands. The warm-start recipe does
this automatically and writes all stages to its experiment directory.

To fit a fresh model on existing replay before self-play, set
`replay.initial_dataset` and `training.prefit_steps`. Use
`uv run python run_warm_start.py plan` for a read-only preview of the historical
CP26→CP37 comparison. On explicit launch, `historical` trains only the 204k
student and evaluates it against saved 99k checkpoints. It requires the built
[native backend](../native_backend/README.md), the original CP26 replay archive
and receipts, `zstd`, and the recorded 99k run through CP37.

During prefit, the student samples with replacement from the 4,194,304
positions in the CP26 replay. Its budget matches the 92 million draws from
24.9 million archived positions in the Go study, rounded to the nearest batch
of 256. This gives 60,535 updates and 15,496,960 draws, or 3.695 draws per
archived position on average. [Go pretraining procedure](https://arxiv.org/html/2406.12843v3#A6.SS4)

After all training finishes, the runner evaluates five prefit checkpoints
against frozen 99k CP26. They cover 8,192, 16,384, 27,393, 40,960 and 60,535
optimizer updates (about 0.5, 1, 1.67, 2.5 and 3.695 draws per archived
position). The last snapshot also serves as student generation 0.

Online training uses a replay ratio of 8 per newly generated position for
11 generations of 2,048 games. At generations 1, 3, 5, 8 and 11, the student
plays frozen CP26, its previous evaluated checkpoint and the 99k checkpoint at
the same number of added games (CP27, CP29, CP31, CP34 and CP37). Each of
those historical checkpoints also plays CP26 so the report can show both
trajectories against a common opponent.

The complete panel has 25 matchups and 3,200 full games. Each matchup uses
the same 64 seeds with swapped seats, search 512 per side, zero temperature
and no root noise. The report includes paired 95% intervals and elapsed
training times. Rerunning the same plan reuses completed matches.
The compressed input stays intact. The trainer releases its temporary 8.42 GiB
extraction before saving the student's replay. Allow about 20 GiB free.

The historical experiment's output defaults to `.runs/cp26-to-cp37-warm-start`.
Its strength report is `comparison/historical-trajectory.md`. The future
launch command from a clean checkout is `uv run python run_warm_start.py historical`.
Add `--allow-dirty` to record a run from a modified checkout. For the older
experiment that starts **after** CP37 and generates new teacher games, use
`cp37-plan` to preview, or `student` or `paired` to launch.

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

The [experiment index](experiment-index/README.md) brings the local studies and these topic reviews together.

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
