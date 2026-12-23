# Frozen search checks

Run `uv run pytest tests/test_search_positions.py tests/test_search_batching.py tests/test_search_storage.py`
to check tactical choices, exact scores and search parity without the original model.
For new comparisons use [search diagnostics](search-diagnostics.md).
The [iteration 119 sweep](https://github.com/noahbkim/skyjo/blob/7ad5cd08fee76c7155a770cfa3e636d2cc174037/run_search_strategy_benchmark.py)
and its [implementation](https://github.com/noahbkim/skyjo/blob/7ad5cd08fee76c7155a770cfa3e636d2cc174037/src/skyjo/experiments/search_strategy_benchmark.py)
are preserved alongside the [findings](findings/search-budget.md) in Git history.

`configs/benchmarks/search_positions.json` contains the two reported giveaways
(zero-based recording frames 53 and 112), the 17 previously frozen exact endgames,
and eight previously frozen replay controls stratified by phase and hidden-card
count. Each state is self-contained. Provenance includes recording, checkpoint,
and previous fixture hashes. The historical sweep required the iteration 119 checkpoint. The checks above use only public board states and recorded decisions.

The GIVE → TAKE transitions are deterministic. The opponent's last replacement
reveals a hidden card, but always clears the visible 9/9/? or 12/12/? column. The
opponent's visible score drops 22→4 or 50→26 regardless of that reveal. The engine
regression tests check this distinction rather than freezing a random successor.
Avoiding a giveaway does not prove that a replacement action is optimal: another
replacement can reveal the same rank by chance.

The 17 exact endgame action-value references are rechecked using engine
enumeration, including optimal final placement after DRAW or TAKE. They measure
lost terminal win probability. The eight replay controls have no oracle and
only describe distributions, values, work, and timing; this small stratified
sample cannot establish population-level playing strength.

## Learned/uniform priors and visit/Q selection

Set `SEARCH_CHECKPOINT` to a two-player checkpoint for the following comparisons.

`configs/benchmarks/clearing-alphazero.toml` compares four methods using the
existing position-diagnostic runner: learned or uniform group priors, each with
visit-based or highest-Q final selection. All retain PUCT, mean-return valuation,
zero FPU, c_puct=1.5, sampled ordinary chance, one boundary sample and visit targets.
Uniform priors apply at every decision node; Q selection considers evaluated
choices only. This is the named AlphaZero preset, not the historical mixture
search. These are comparison recipes, not recommended training changes.

```sh
uv run python run_search_diagnostics.py run \
  --checkpoint "$SEARCH_CHECKPOINT" \
  --suite data/search-positions \
  --plan configs/benchmarks/clearing-alphazero.toml \
  --output .runs/clearing-comparison
```

The plan uses seeds 0–3 and 8,192 visits. Discovery, first acceptance and stable
acceptance within that horizon are different measurements. The suite also includes
TAKE/CLEAR positions; the archived initial experiment selected only the giveaways.
[Findings and archived provenance](findings/search-budget.md) preserve that result.

Four matching contestant files live in `configs/search-strategies/`. To isolate
visit-versus-Q acting with the same frozen model and 256 visits:

```sh
uv run skyjo compare \
  --control "$SEARCH_CHECKPOINT" \
  --control-settings configs/search-strategies/alphazero.toml \
  --variant-settings configs/search-strategies/alphazero-q.toml \
  --seed-count 128 --seed 20261016 --workers 8 --threads 1 \
  --runs-dir .runs/search-faceoffs
```

Omitting `--variant` reuses the control checkpoint. These files specify 256 visits;
edit both to change the budget (`--iterations` only fills an omitted value).
Each seed plays both seats, so 128 seeds produce 256 games. Use the uniform recipes
to isolate priors, keeping evaluator and valuation fixed. Compare evaluator work
and elapsed time as well as visits; tactical success is not a strength result.

Add `--first-round` to stop at the first round boundary from zero cumulative
scores. This preserves normal scoring, including doubling, and reports round
scores plus paired score-margin/win-credit summaries. Search still evaluates
full-game outcomes: this measures opening-round performance, not full-game
strength. Use separate fresh seeds for a confirmation comparison.
