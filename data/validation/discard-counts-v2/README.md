# Discard-count grid v2

This panel contains 2,400 distinct synthetic two-player positions in 136 matched sweeps. Each sweep moves one useful card at a time from the unseen pool to the discard pile and returns one card of another rank to the pool. Both boards, the visible offer, prior scores, seat, phase, clocks, legal moves and unseen denominator stay fixed. The denominator includes face-down board cards. The frozen v1 panel remains available for reproducing the original four-level results.

| Decision | Matched grid | Positions |
| --- | --- | ---: |
| Midround flip for a clear | 0–8 target matches × 0–8 other matches, for two board layouts and four ordered rank pairings | 648 |
| Final flip when only a clear can win | 0–8 matches × unseen pool sizes of 16, 40, 80 and 118, for target ranks 6, 8, 9 and 11 | 144 |
| Final placement for a low score | Every winning-card count × three tie-card counts, for two boards, two cutoffs and two offered cards | 804 |
| Final draw-or-take for a low score | Same endgame grid before the card is chosen | 804 |

In the score-only endings, the cutoff is either four or five. A lower card wins when flipped in the last hidden slot. The cutoff card ties. The initial number of useful low cards is 27, 28, 37 or 38 depending on the board and cutoff. The known offer either guarantees a tie if placed in the hidden slot, or is a twelve. The grid independently varies the remaining tying copies across 0, 4 or 9 for the tie offer and 0, 5 or 10 for the twelve. The sequence buries low ranks in a deterministic round-robin order. The pile composition is synthetic. Each curve describes one controlled board and discard sequence.

### Results

The offline explorer shows every sweep for CP13, CP26 and the pooled 1M student, with raw estimates, mean 512-visit search estimates and exact terminal credit. Select a board and the second grid coordinate to see every intermediate discard count. [Explore the grid](../../../.runs/diagnostics/discard-grid-v2-20261211/explorer.html) · [Comparison report](../../../.runs/diagnostics/discard-grid-v2-20261211/report.md) · [Per-position comparison CSV](../../../.runs/diagnostics/discard-grid-v2-20261211/grid-values.csv.gz)

### Score or rebuild

Run these commands from the repository root.

```sh
uv run python -m experiments.discard_validation.score CHECKPOINT.pth /tmp/grid-scores.json --grid --search
uv run python -m experiments.discard_validation.panel /tmp/grid-positions.jsonl.gz --grid
uv run python -m pytest -q experiments/discard_validation/test_panel.py
```

Omit `--search` for raw policy and value alone. Add `--boundary-checkpoint SCORE_CURVE.pth --settlement-samples-per-visit 100` for the CP26 and pooled 1M search configuration. Search uses a new tree for every position and seed, zero root noise and most-visited-group selection. Scores and choices from every seed are saved in the JSON output. [Scorer](../../../experiments/discard_validation/score.py)

Each gzip-compressed JSON Lines row contains the engine state and action labels. Use `block` to match positions. `target_remaining` and the numeric `level` both give useful copies still unseen. `additional_buried` counts newly buried copies relative to this sweep's starting pool. `target_buried` includes copies already buried at the start. `other_remaining` and `tie_remaining` identify the second axis where applicable. For terminal rows, `outcome_counts` gives integer win, tie and loss counts for each action in `legal_actions` order. Draw-or-take labels account for choosing a placement after seeing the drawn rank. The labels enumerate rank assignments without replacement.

The uncompressed SHA-256 is `36a491529582a6e95d35ebf139b5bea80a91dd30d0c6fad58e650ea1c2b22977`. [Frozen positions](positions.jsonl.gz) · [Builder](../../../experiments/discard_validation/panel.py) · [Engine verification](../../../experiments/discard_validation/test_panel.py)
