# Exact endgame validation v1

Use this set to measure how much full-game win credit a two-player checkpoint gives up on the final turn. Each of the 1,002 public boards has exact win, tie and loss counts for every legal move. The 439 boards where moves have different values come from 245 deals. The complete set covers 554 deals.

| Decision | Positions | Positions where the move changes expected credit |
| --- | ---: | ---: |
| Draw blind or take the discard | 448 | 236 |
| Place a drawn card or discard it and flip | 437 | 174 |
| Place a card taken from the discard | 117 | 29 |

### Score a checkpoint

Run from the repository root with a two-player checkpoint supported by the native CPU evaluator. The command prints the two searched endgame metrics and writes per-position moves, exact regret, optimal-choice rates, and whole-deal intervals to a new file. The frozen dataset is self-contained for scoring.

```sh
.venv/bin/python -m experiments.endgame_validation.score /path/to/checkpoint.pth /tmp/endgame-scores.json
```

Use `--visits N` to change the search budget from 512. Each output also records total search time and the number of searched decisions, counting the four repeats.

The primary score is mean percentage points of full-game win credit lost on the 203 consequential final placements. For each board, subtract the selected move’s credit from the best legal credit. A win earns 1, a tie ½, and lower regret is better. The 236 consequential draw-or-take decisions have their own score. The raw move maximizes the network’s probability of an individual legal action. Search uses 512 visits, most-visited selection, zero acting temperature and zero root noise. Each consequential board gets four common search seeds. On a board where all moves tie, every choice has exactly zero regret. The scorer skips these searches. [Search settings](../../../experiments/endgame_validation/search.json) · [Scorer](../../../experiments/endgame_validation/score.py)

| Reference checkpoint | Placement regret, raw / search (pp) | Draw-or-take regret, raw / search (pp) |
| --- | ---: | ---: |
| Original 204k CP13 | 0.623 / 0.168 | 0.330 / 0.131 |
| Baseline CP15 | 0.597 / 0.243 | 0.289 / 0.127 |
| Full-auxiliary CP15 | 0.687 / 0.171 | 0.335 / 0.117 |

The reference runs used the frozen CP15 arena executable. The result files record checkpoint and binary hashes. The comparison report includes confidence intervals and reproduction commands. [Reference results](../../../.runs/diagnostics/exact-endgames-v1-20261208/report.md)

To compare boundary treatments at the same 512 visits, use a separate output for each setting. Omit both options for the original one-sample search. Set the sample count to 1 to isolate the score head, or to 100 to average more possible reveals per uncertain visit. Every legal outcome on v1 ends the match, so only the sample count can affect a move here. On the 203 consequential placements, 100 samples reduced baseline CP15’s regret from 0.243 to 0.121 pp. The companion study also evaluates the score head on 256 held-out boards where play can continue. [Boundary search comparison](../../../.runs/diagnostics/endgame-boundary-comparison-20261208/report.md)

```sh
.venv/bin/python -m experiments.endgame_validation.score /path/to/checkpoint.pth /tmp/endgame-scores-100.json \
  --boundary-checkpoint .runs/cp13-boundary100-20261207/boundary.pth --settlement-samples-per-visit 100
```

### Holdout and coverage

All source games come from the CP13 teacher's reserved test split, games 9216–10239. Reserve **all 1,024 deal seeds** for evaluation, including deals with no eligible board. The competitive training pool already excludes these seeds across all included sources. The build checks them against each registered training input of the evaluated checkpoints. The same source deals have previously supplied aggregate test metrics. Use the separate tuning split for tuning or training-example selection. [Seed list and checks](manifest.json) · [Original split](../../../.runs/cp13-three-arm-20261206/snapshots/test.json)

The panel retains every qualifying final placement on these deals. All legal moves and all possible hidden assignments must end the match. For the preceding draw-or-take decision this condition applies to **every legal placement after every possible draw** and after taking the discard. Assignments use the public unseen rank counts without replacement. DRAW lets the player see the rank and then choose its best placement before learning any hidden board cards. TAKE uses the best placement for the known discard. Tied best follow-ups use the lowest legal action index for the reported win/tie/loss breakdown. All tied actions have the same win credit.

There are 448 positions with one hidden card, 373 with two, and 181 with three. Both seats and final rounds 3 through 13 occur. On 29 final placements, only some legal actions preserve a guaranteed win. Drawing is strictly better on 200 draw-or-take boards and taking the discard on 36. The source is ordinary CP13 self-play, so frequencies reflect the eligible boards that policy reached. Earlier voluntary closes, positions requiring deck recycling, and endings with more than three hidden cards lie outside v1.

### Data format and rebuilding

[Positions](positions.jsonl.gz) is gzip-compressed UTF-8 JSON Lines. Each row contains the public engine `state`, source game, round, entry and deal seed, absolute acting seat, action phase, cumulative scores in actor order, hidden count, recorded action, and the legal and optimal actions. Row `i` of `outcome_counts` gives integer wins, ties and losses for `legal_actions[i]`. All rows for a board share `assignments_per_action`. The score of an action is `(2 * wins + ties) / (2 * assignments_per_action)`. The scorer gives the model only the board and legal mask. The stable content hash is the SHA-256 of the uncompressed JSON Lines in source order. [Manifest](manifest.json)

On the research machine the following command rebuilds from the original verified replay histories into a new directory. The benchmark labels were independently reconstructed for all 7,842 legal-action entries. [Build code](../../../experiments/endgame_validation/build.py) · [Verification receipt](../../../.runs/diagnostics/exact-endgames-v1-20261208/verification.json)

```sh
.venv/bin/python -m experiments.endgame_validation.build /tmp/exact-endgames-v1-rebuilt
```
