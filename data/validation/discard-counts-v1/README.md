# Discard-count validation v1

The follow-up grid covers every integer winning-card count and varies the number of competing matches, the unseen pool size and the number of tying cards. [Discard-count grid v2](../discard-counts-v2/README.md)

Use this set to test whether a two-player checkpoint changes its policy and win estimate when useful cards disappear from the unseen pool. It contains 40 synthetic setups, each at four levels of depletion. Within a setup, the public board, offered card, scores, acting seat, legal moves, turn, countdown and unseen pool size stay fixed. Each additional buried target card exchanges places with a buried card of another rank.

| Decision | Setups × levels | Exact reference |
| --- | ---: | --- |
| Flip for a clear during play | 16 × 4 | The target column has 8, 4, 1 or 0 matching cards left. A second column always has 4 matches left. Both hidden slots can be flipped. |
| Flip for the only winning clear | 8 × 4 | Only the flip can win, and only by completing the target column. Exact win probability falls from 8/118 to zero. |
| Last placement with winning low cards | 8 × 4 | A card below the score cutoff wins when revealed in the last hidden slot. Four setups also offer a known card that guarantees a tie if placed there. |
| Last draw-or-take with winning low cards | 8 × 4 | Both actions have exact win, tie and loss counts. After a blind draw, the player sees its rank before choosing the best placement. |

The two score-only families use cutoffs of four and five. Every legal line ends the game without clearing a column. Each sweep starts with its available low cards, then buries half, all except one, and all. In the four setups per phase with a twelve on offer, the tie rank is also exhausted, so removing the last winning card makes a loss certain. The 160 rows contain 148 distinct public states because two choices of compensating rank converge on the same exhausted clearing board.

### Worked example

In `score_flip-board0-below4-tie`, the opponent finishes on 102 points. Placing the offered four in the hidden slot ties. Flipping wins on a card below four and ties on a four. There are nine unseen fours throughout.

| Winning cards / unseen | Chance the flip wins | Flip credit, counting a tie as ½ | Best move |
| ---: | ---: | ---: | --- |
| 28 / 51 | 54.90% | 63.73% | Flip |
| 14 / 51 | 27.45% | 36.27% | Place the four |
| 1 / 51 | 1.96% | 10.78% | Place the four |
| 0 / 51 | 0.00% | 8.82% | Place the four |

### Score a checkpoint

From the repository root, run the CPU scorer with a two-player checkpoint and a new output path.

```sh
uv run python -m experiments.discard_validation.score /path/to/checkpoint.pth /tmp/discard-scores.json
```

Add `--search` for four fresh 512-visit searches on every position, including forced losses. The output retains the raw evaluation and adds one result per search seed with visits, actual choices, actor-seat root values and the same matched contrasts. For 100 settlement samples per uncertain visit, also pass `--settlement-samples-per-visit 100 --boundary-checkpoint /path/to/score-curve.pth`. Search policy mass is the fraction of visits, divided equally across members of an equivalent-action group. The chosen action is the representative of the most-visited group.

The scorer reports the average within-setup change from plentiful to exhausted in percentage points. For midround clears, read the change in policy mass on the target flip alongside its exact immediate clear chance. Other strategic consequences of the move can affect policy mass. For terminal cases, compare the change in the actor's value estimate with the change in optimal win credit. The output also counts directionally correct adjacent changes where the reference falls, measures greedy regret across all four levels, and counts setups where the greedy choice is optimal at both ends of a required switch. The per-position results include all legal policy probabilities. [Scorer](../../../experiments/discard_validation/score.py)

### Reference checkpoints

A follow-up scored CP13, CP26 and the pooled 1M student with and without 512-visit search on all 160 positions. All three searched players chose an optimal move on every consequential terminal position at each of four seeds. [Three-model results and depletion curves](../../../.runs/diagnostics/discard-search-20261211/report.md)

Both checkpoints gave the guaranteed tie higher priority as winning cards disappeared. Both made the optimal switch at the placement decision on 4/4 setups. At the earlier draw-or-take decision, both still chose a blind draw on all four exhausted boards, where taking the discard was optimal.

| Plentiful-to-exhausted change | Exact | Original 204k CP13 | Pooled 1M student |
| --- | ---: | ---: | ---: |
| Value drop when only a clear can win, 8 setups | 6.78 pp | 1.42 pp | 0.25 pp |
| Value drop on final flips with a twelve on offer, 4 setups | 67.03 pp | 4.25 pp | 3.85 pp |
| Value drop on draw-or-take with a twelve on offer, 4 setups | 89.60 pp | 2.91 pp | 3.48 pp |
| Midround setups where target-flip policy mass fell | — | 10/16 | 4/16 |

These are raw network evaluations on a fixed panel with deliberately extreme discard histories. They measure sensitivity on these setups. The public observation includes both discard and remaining-rank counts, so it supports either route to the answer. [CP13 results](../../../.runs/diagnostics/discard-counts-v1-20261211/reference-cp13.json) · [Pooled 1M results](../../../.runs/diagnostics/discard-counts-v1-20261211/pooled-1m.json)

### Positions and verification

Each gzip-compressed JSON Lines row includes the public engine state, matched block ID, depletion level, target face values, target action, buried and remaining target counts, unseen denominator and ordered legal actions. Terminal rows also contain integer `outcome_counts` in legal-action order, with columns for wins, ties and losses from the acting player's seat. The chance of the next unknown card being useful is `target_remaining / unseen`. For draw-or-take the full move can also win after other draws. [Frozen positions](positions.jsonl.gz)

The builder uses the public deck composition and the exact endgame oracle. The panel test independently plays every legal terminal move through the engine, including each possible draw, follow-up placement and hidden rank. For midround boards it enumerates the reveals for both candidate clears. It also checks the matched-state invariants and a byte-identical rebuild of the uncompressed dataset. [Builder](../../../experiments/discard_validation/panel.py) · [Verification](../../../experiments/discard_validation/test_panel.py)

```sh
uv run python -m experiments.discard_validation.panel /tmp/discard-counts-v1.jsonl.gz
uv run python -m pytest -q experiments/discard_validation/test_panel.py
```
