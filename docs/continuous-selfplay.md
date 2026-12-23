# Continuous local self-play

`run_selfplay.py` lets CPU workers make games while a learner fits on CPU, MPS,
or CUDA. Run the commands from the repository root on a local macOS or Linux
filesystem. A **bank** holds immutable
shards of complete games. A **snapshot** is a small file selecting games from
that bank. Each learner has its own output directory and publishes a loadable
checkpoint after a completed fit.

## Fit two architectures on the same teacher games

These examples use the bundled checkpoint, one search visit, and small fit
budgets for a quick local check. Substitute a trained checkpoint and your
self-play recipe when building a research bank. The checkpoint determines the
actor architecture. The generation recipe determines search, game seeds,
worker settings, and which auxiliary targets are stored.

```sh
work=.runs/continuous-demo
teacher=native_backend/inputs/checkpoint.pth
uv run python run_selfplay.py generate "$work/teacher" \
  --config configs/smoke.toml --checkpoint "$teacher" --games 4
uv run python run_selfplay.py snapshot "$work/teacher" "$work/first-four.json"
uv run python run_selfplay.py fit "$work/small" --config configs/smoke.toml \
  --snapshot "$work/first-four.json" --steps 8
```

For a different architecture, save this as `configs/local/rich-student.toml`.
The separate seed also gives the student's later self-play a fresh sequence of deals.

```toml
extends = "../smoke.toml"
seed = 1

[model]
name = "equivariant_rich_board_v1"
```

```sh
uv run python run_selfplay.py fit "$work/rich" --config configs/local/rich-student.toml \
  --snapshot "$work/first-four.json" --steps 8
```

Both students read exactly the same training rows. To keep growing the bank,
repeat `generate` with a higher total `--games`, or omit the limit and stop it
with Ctrl-C. You can take snapshots while it runs. `snapshot --start A --stop B`
selects game IDs from A inclusive to B exclusive. The default covers the
contiguous completed games available when the snapshot is taken. Keep the bank
and snapshot files available to readers. Training arrays are memory-mapped and
stored per shard. Histories are compressed and can be reopened to derive labels
from the recorded decisions, policies, and round outcomes.

```python
from pathlib import Path
from skyjo.experiments.selfplay_bank import SnapshotReplay
from skyjo.learning.targets import build_training_batch

replay = SnapshotReplay(Path(".runs/continuous-demo/first-four.json"))
game = replay.read_game(0)
print(game.result.final_scores, replay.game_provenance(0))
with_doubling = build_training_batch(game.result, {"round_doubled": 1.0})
```

## Reuse competitive games across runs

For new training runs, draw from the available strong self-play checkpoints
and recorded face-offs against competitive opponents. Select sources by the
players and search settings before inspecting which side won. Include wins,
losses and ties with their recorded targets. The face-off report's
`training_snapshot` field identifies the replay to include.

```sh
uv run python run_selfplay.py pool "$work/competitive-v1.json" \
  --source "$work/teacher-all.json" --source "$work/arena/faceoff-replay/snapshot.json" \
  --exclude "$work/tune.json" --exclude "$work/test.json"
uv run python run_selfplay.py fit "$work/pooled-student" --config configs/smoke.toml \
  --snapshot "$work/competitive-v1.json" --steps 8
```

Each `--source` is a completed snapshot. The pool references the stored rows
and histories on disk. Excluding a deal removes every game with that
play seed, including both seats of a face-off and games from another source.
Overlapping ranges from the same bank are rejected. Distinct trajectories from
different actors on a shared training deal can both contribute. Rows are sampled
uniformly across the pool, so each source's weight follows its number of retained
positions. `skyjo.experiments.replay_pool.open_replay(path)` opens a pool or a
single snapshot for inspection.

The two-player pool automatically excludes the [reserved validation deals](../src/skyjo/experiments/holdouts.json)
for [endgame and tactical scenarios](../data/validation/scenarios-v1/README.md).
`fit` checks the selected ranges of older pools and direct snapshots too. If a
reserved deal appears, build a new pool from the sources before fitting.
Custom trainers can use `replay_pool.open_training_replay(path)` to apply the
same check. The original faceoff histories stay available for evaluation.

Give each expanded pool a new name. Pass that versioned filename to `fit` so
the same command also resumes the learner after a newer pool is published.
For an architecture comparison, use the same frozen pool and optimizer budget
for every arm. Once a student trains on a face-off, use fresh paired deals to
measure that student's strength.

## Let a student feed new weights back to its workers

Start the following commands in two terminals from the repository root.
Use the rich student's completed fit as both the initial actor and the
learner's starting point. The branch has its own bank and publication directory.

```sh
work=.runs/continuous-demo
student="$work/rich/checkpoints/fit-000001.pth"
uv run python run_selfplay.py generate "$work/student-games" \
  --config configs/local/rich-student.toml --checkpoint "$student" \
  --follow "$work/online/published.json"
```

```sh
work=.runs/continuous-demo
student="$work/rich/checkpoints/fit-000001.pth"
uv run python run_selfplay.py fit "$work/online" --config configs/local/rich-student.toml \
  --initial-checkpoint "$student" --bank "$work/student-games" \
  --every-games 4 --steps 8 --max-fits 2
```

The learner publishes twice in this example. The generator keeps working until
stopped. Each dispatched task finishes with its assigned model. A newly
dispatched task can use the latest publication. Multiple model versions can
therefore contribute to one fit, and each game's shard records its producer.

| Setting | What it controls |
| --- | --- |
| `execution.workers`, `selfplay.games_per_task`, `selfplay.concurrent_games` | Local CPU processes, games assigned per task, and games active within each task. |
| `--every-games` or `--every-positions` | Amount of fresh experience required before the next automatic fit. The position threshold finishes the crossing game. |
| `--steps` or `--replay-ratio` | Optimizer updates per fit, or sampled positions per newly retained position. Automatic mode defaults to the recipe's replay ratio. |
| `--window-positions` | Caps the sampled window at a whole-game boundary. Allow room for at least the newest game. Omit to sample the full prefix. All committed games remain on disk for future snapshots. |
| `--recovery-steps` | Frequency of private learner recovery checkpoints during a long fit. Workers follow completed publications. |

Increase the fresh-data threshold and the step budget independently for longer
generation and fitting intervals. With a replay ratio, the fresh positions
determine the update budget, and fractional minibatch credit carries forward.
A configured cosine schedule spans one full fit.
Data committed while fitting becomes eligible for subsequent fits. Use
`--backend native` on generation for compatible two-player search recipes.
[Native setup and supported backends](../native_backend/README.md)

To resume, repeat the original command with the same bank or learner directory.
`--games` and `--max-fits` are totals. Repeating a completed manual fit with the
same inputs returns its publication. To branch or request additional manual
steps, use a new output and pass the earlier checkpoint to `--initial-checkpoint`.
An interrupted fit resumes from its latest private recovery checkpoint and
repeats any work since that save using the recorded sampling state.
Each learner writes `progress.json` during fitting, `fits/` for completed fit
records, and `published.json` with the checkpoint path relative to the learner
directory and its SHA-256 digest.
