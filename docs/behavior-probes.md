# Checkpoint behavior probes

Compare two-player models on 748 fixed decisions. The same states run on CPU from a saved checkpoint or during checkpoint validation. Training uses the packaged board fixtures, including the game-derived boards, so a fresh checkout can run the suite without the original replay archives.

## Run a comparison

From a development install (`uv sync --locked --group dev`), supply one or more checkpoints and a new output directory. Labels identify models with the same filename.

```sh
uv run python run_behavior_probes.py \
  --checkpoint "$EARLY_CHECKPOINT" --label early \
  --checkpoint "$LATE_CHECKPOINT" --label late \
  --output .runs/diagnostics/early-vs-late --search
```

Omit `--search` for the fast policy curves. Repeat `--search-label NAME` to search selected models in a larger comparison. Search uses the Python reference engine, 512 visits, zero acting temperature, zero noise, and seeds 0–3, with a fresh tree for each position and seed. The 38 selected positions include ten pair-building cases where the forced placement after taking gets its own search. This produces 192 searches per selected checkpoint. Saved native search diagnostics from the interactive game appear separately.

Open `report.md` for the figures and comparisons. The manifest identifies each checkpoint and the precise suite by SHA-256. `positions.jsonl` contains every public state and its event definitions. `policy.jsonl` retains all legal-action probabilities, the acting player's win estimate, and the greedy move. `search.jsonl` adds per-group priors, visits, selected moves, and win estimates. Grouped means, paired checkpoint differences in percentage points, and same-board score contrasts are available alongside them.

## Read the probes

| Probe | What one curve measures |
| --- | --- |
| Build a pair | The probability of taking the second eight or ten times the conditional probability of placing it in the matching column. Two board layouts and two compensating discard ranks per target keep unseen pool size fixed across 0, 2, 5, and 8 buried copies. The numerator and denominator of the next matching draw are saved per state. |
| Break a pair | On ten successive boards from the CP13 game, branch before the draw and always offer a twelve. Compare replacing a paired eight, discarding and flipping, and replacing elsewhere. Separate synthetic boards cross a drawn two or eleven with two or six hidden cards and a hidden or visible third slot. |
| Opening reveal | Probability of choosing below, by the first card's face value. The right-hand move receives the remaining probability. The two chooser orders have separate curves because the second chooser has seen another opposing card. |
| Game score | On two build layouts and two break layouts, compare a 20-point lead, tie, and 20-point deficit at maximum totals of 30 and 90. Total variation is half the sum of absolute changes in action probabilities. For pair building, the distribution includes drawing blind and each possible take-and-place move. |
| Keep a draw | Offer every rank to each of 32 pre-draw boards from distinct games, sampled across hidden-card counts. Each board gets equal weight at each rank. A keep is a replacement after a blind draw. The report includes policy mass, greedy rate, visible and hidden destinations, and immediate clears. |
| Exact last move | Discarding the twelve and flipping the final card wins only on a ten. All replacements lose. Enumerating every legal move and hidden outcome yields flip win chances of 8/118, 6/118, 3/118, and 0. Compare the searched flip value with those odds and the model's position value with the attainable range. |

The eights timeline holds the offer fixed. The opponent's board, the available flip destinations, and the number of hidden cards still evolve. Each model sees the recorded trajectory even when it would have played differently. The score experiment holds the public board fixed while changing only prior-round totals. The draw curves describe offered-card opportunities on these reference boards. Only the exact endgame supplies a win-probability oracle.

## Use during training

```toml
[validation]
behavior_probes = true
```

The default is off. When enabled, the standard and native two-player trainers evaluate the saved weights at initial, prefit, periodic, and final checkpoints. The warm-start launcher also accepts `--behavior-probes`. Look for `behavior_probes` events in `trajectory.jsonl` and `metrics/behavior-<checkpoint>.json` for the complete per-position results. The event records the optimizer step, checkpoint identity, suite fingerprint, and selected probabilities. Search runs only through the standalone command.

## First baseline

Historical CP26, CP31, and CP37 and warm-start CP0, CP5, CP11, and CP13 were evaluated on the same panel. Historical CP37 and student CP11 have the same 22,528 added self-play games. Student CP13 played the recorded game. The local baseline includes the four-seed search comparison of CP37 and CP13. [Report and curves](../.runs/diagnostics/behavior-probes-v1-baseline/report.md)

| Checkpoint | Build tens, 0 buried | Build tens, 8 buried | Break the eights on turn 25 | Keep a drawn three |
| --- | ---: | ---: | ---: | ---: |
| Historical CP26 | 22.1% | 22.2% | 26.0% | 67.6% |
| Historical CP31 | 23.2% | 21.5% | 28.9% | 68.2% |
| Historical CP37 | 27.3% | 26.8% | 21.6% | 67.8% |
| Student CP0 | 28.1% | 22.6% | 26.7% | 67.5% |
| Student CP5 | 31.9% | 27.6% | 17.2% | 67.6% |
| Student CP11 | 28.9% | 23.6% | 32.7% | 65.4% |
| Student CP13 | 23.6% | 19.9% | 34.4% | 66.1% |

Entries are raw policy probabilities. At turn 25, fresh search broke the eights in four of four seeds for CP13 and zero of four for CP37. In the exact control with all eight remaining tens buried, CP13's value head predicted 6.4% win credit. All legal moves lose, and all four searches valued the indicated flip at zero.
