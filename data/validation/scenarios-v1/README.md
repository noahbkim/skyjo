# Held-out endings, clears and giveaways

Use these 35,728 two-player cases to test what a checkpoint chooses. There are 7,464 decisions with exhaustive labels and 28,264 tactical cases. A tactical case measures a specific move preference. Only the exhaustive labels support optimal-move accuracy.

## Score a checkpoint

Run from the repository root. Supply a new output path. Scoring uses the CPU and the [frozen public positions](positions.jsonl.gz). No match archive or compiled backend is needed.

```sh
uv run python -m experiments.scenario_validation.score "$CHECKPOINT" /tmp/scenarios.json
```

The [scorer](../../../experiments/scenario_validation/score.py) follows greedy policy play, aggregating equivalent actions for checkpoints trained with group normalization. It uses no search. Each prediction stores the selected move, policy by action ID, actor's value, and metrics. Join on `id`. A discard offer also has an `after_take` prediction for its forced follow-up. The checkpoint and panel hashes identify a run. The summary reports position means with pointwise 95% percentile intervals from 10,000 bootstrap resamples of whole deals. Use the same cases when comparing checkpoints. [B3 and B9 reference results](../../../.runs/diagnostics/heldout-scenarios-20261222/report.md)

## Exact final response

| Summary key | Cases | Cases whose legal moves differ in value | Objective |
| --- | ---: | ---: | --- |
| `game/draw_or_take` | 790 | 615 | Full-game win credit |
| `game/placement` | 1,046 | 563 | Full-game win credit |
| `round/draw_or_take` | 2,814 | 2,413 | Round win credit |
| `round/placement` | 2,814 | 1,839 | Round win credit |
| `margin/draw_or_take` | Same round cases | 2,814 | Opponent's charged points minus own |
| `margin/placement` | Same round cases | 2,814 | Opponent's charged points minus own |

A win earns 1 and a tie earns ½. The summary uses only cases where the objective distinguishes moves. Any tied best move counts as correct. `optimal_pct` measures greedy accuracy and `optimal_mass_pct` measures total probability assigned to optimal moves. Regret is the loss from the chosen move relative to the best legal move, in percentage points of credit or actual charged points.

The [solver](../../../experiments/scenario_validation/endings.py) enumerates ordered assignments of up to three unseen cards without replacement using the public rank counts. It applies the repository engine's column clears, finisher doubling and no-progress rules. No recycling is needed. It averages hidden assignments **before** choosing a placement. For DRAW it chooses the best placement separately for each observed draw, then averages over draws. TAKE uses the best placement of the known card. Each objective gets its own best continuation. This grades the acquisition decision in isolation.

The game subset takes the observed final turn only when every move and every possible reveal ends the game. Draw-or-take also requires this for every possible follow-up, including every draw rank. A placement can qualify when its predecessor fails. The round subset takes one uniformly sampled eligible earlier round per game with such a round. The two round objectives can disagree. Neither claims to solve the value of playing future rounds. Voluntary decisions to close before the final response are outside this panel.

## Tactical tests by face value

For each family and rank 1–12 there are 256 unedited examples from different deals. A separate matched sweep uses the same 256 anchors within a family across all ranks. At each rank, compare the intact pair with a control that swaps two visible cards on that board. The swap preserves visible points, card counts, hidden slots, scores and the unseen pool, and removes only the target pair. Across ranks the two matched cards and the offered, held or outgoing card are exchanged with the unseen pool. Edited boards conserve all cards but need not have occurred in play.

| Family | Event in `chosen_pct` | Event probability in `mass_pct` |
| --- | --- | --- |
| `offer` | Take the discard **and** clear your column | Take probability × conditional clearing probability |
| `drawn` | Clear immediately with the card actually drawn | Probability of all clearing replacements |
| `giveaway` | Replace a different face-up card, exposing the target rank to an opponent who can take and clear | Probability of all such replacements for that rank |

For example, compare `giveaway/natural/10`, `giveaway/matched/10` and `giveaway/matched/2`. The split case tracks the same replacement slots even though the clear is gone. Positive effects mean more own clears with the pair intact, or fewer giveaways when the opponent has a pair. `effect_10_minus_2` subtracts the paired effect at two from that at ten on each anchor. Inspect both the split and intact rates. A card rarely exchanged even on split boards leaves little room for the threat to change greedy play.

* Natural examples come from ordinary turns before the countdown, regardless of whether the historical player made the move. A giveaway requires another visible exchange that gives no clear. Hidden replacements, discarding and flipping, same-rank exchanges and replacements covered by one's own triplet are outside the giveaway event. The opponent may decline the clear.
* The main giveaway sweep holds a nonpositive incoming card, with no immediate own clear and a visible safe alternative. Two and ten always address the same single slot. At other ranks an additional matching visible exchange may become available. The field `third_hidden` flags any hidden completion slot for the original pair.
* `late_giveaway` adds **154** matched anchors at ranks 2 and 10 only, giving 616 additional cases. This exploratory check was added after seeing B3 rarely exchange twos. The actor has one hidden card left, holds a nonpositive card and has no other unpaired visible card above one. Each rank has one target exchange. Compare it separately from the main sweep.
* These are balanced opportunities. Their frequency does not estimate how often players see such positions. A clear may cost the game, and a giveaway can be worthwhile.

## Provenance and reuse

The [manifest](manifest.json) reserves both seat orders of 2,816 deals from blocks 016–103 of the [B9 vs B3 faceoff](../../../.runs/b9-vs-b3-512-20261220/report.md). Blocks 000–015 belonged to an earlier diagnostic. We alternate which seat order supplies each trajectory. The 2,816 selected games span 19,039 rounds. The [source check](https://github.com/noahbkim/skyjo/blob/7ad5cd08fee76c7155a770cfa3e636d2cc174037/experiments/scenario_validation/source.py) verifies the archive, order, checkpoints and seeds. There were no shared seeds with the 99,440-game pooled inventory or either branch study's pilot and main update schedules. This is a training holdout for those inputs. Both checkpoints helped generate the positions, and the match has been analyzed previously.

Reserve every listed deal, including any without a selected case. The [packaged registry](../../../src/skyjo/experiments/holdouts.json) is used by [pool construction and fitting](../../../docs/continuous-selfplay.md#reuse-competitive-games-across-runs). For other training pipelines and future checkpoints, check the training seeds against this registry. Keep edits, both seat orders and every position on a deal together.

The compressed JSON lines repeat a board when it belongs to different tests. `anchor` gives the zero-based block, game within block, round and entry. `condition` distinguishes natural, intact and split rows. `anchor_rank` is the original face value. Decode with `experiments.scenario_validation.panel.decode(row["state"])`. Cards are actor-first, indexed 0–14 for −2 through 12, 15 hidden and 16 cleared. Only public state and legal actions enter prediction. `moves` on offers refers to actions **after** taking. Exact `totals` align with `legal` and hold win, tie and loss counts or signed margin sums. Divide by `assignments` for expectations. Tied follow-ups use the lowest legal index for reporting counts.

The [original builder](https://github.com/noahbkim/skyjo/blob/7ad5cd08fee76c7155a770cfa3e636d2cc174037/experiments/scenario_validation/build.py) used the private match archive. The reference digest covers uncompressed JSON lines in order.

```sh
uv run python -m pytest -q tests/test_scenario_validation.py tests/test_replay_pool.py
```
