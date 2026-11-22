# General architectures, conditioning, and training efficiency

**Decision:** keep `rich82k` as the reference and do not adopt a larger default
from this evidence. General attention is a credible policy-fitting alternative
at similar measured cost, but it does not improve clearing broadly. A cheap
flat network remains a useful comparison, not an overall replacement, even
after correcting numeric input scale.

This November 13, 2026 study challenges the assumption that the card → column →
board hierarchy is the most efficient way to absorb search targets. It compares
fresh models of similar size, separately matching examples seen and measured
learner time. The results support useful structural sharing, but do not establish
a universally superior architecture or stronger play.

## First-principles comparison

All models receive the same 477 observation scalars: 24 card slots with 17
channels each, plus 69 nonspatial features. Player and column membership must
remain available: the same cards regrouped into columns can have different
clearing opportunities. A hierarchy is one way to retain this geometry, not a
necessary consequence of it.

| Model | Learned parameters | Assumptions and allocation |
| --- | ---: | --- |
| Hierarchical `rich82k` | 82,748 | Three local attention blocks, one board block, column/board summaries, rich positional policy head. |
| Global relational transformer | 86,372 | Four full-attention blocks over 24 cards and one context token; geometry biases, shared slot heads, no prescribed column/board pooling. |
| Flat residual MLP | 82,402 | Flattened observation, 128-unit stem and 128/64/128 residual block; distinct coordinate weights, no enforced encoder equivariance. |

No additional prospective clearing indicators, arithmetic rules, afterstates,
or search statistics are supplied; slot inputs already encode cleared status.
All use current `groups` policy normalization, which
adds a structural output rule even to the flat model. Historical
action-normalized fits are context, not direct controls. No board augmentation
is used: initial-reveal coordinates and final-reveal/recycling order require
care before treating network invariances as exact simulator symmetries.

A conventional final LayerNorm was added to the relational model before the
protocol was frozen, after disposable initialization checks exposed excessive
readout scale. All main fits then started from fresh weights and empty Adam.

## Fixed protocol and evidence

Two seeds per model use identical minibatch prefixes, uniform replay sampling,
batch 256, Adam learning rate 0.001 and weight decay 0.0001, and unchanged
policy/value/raw-score/doubling losses. Every fit reaches both 30,000 updates
and 1,320 seconds of synchronized MPS training. Time includes sampling, batch
assembly, transfers, optimization and synchronization; evaluation and artifact
writing are excluded. The time checkpoint is the first completed 100-update
block crossing the budget. Actual overshoot is 0.56–3.98 seconds.

The six fits completed **304,800 updates** in 144.8 elapsed minutes. The flat
models reached 92,500 and 90,900 updates at equal time; the other models reached
approximately 30k. These are machine-specific learner-time comparisons, not
equal FLOPs, energy, or family-optimal tuning.

The training pool contains 2,012,070 positions from 4,383 games. Evaluation
keeps four panels separate: a training monitor with 32,768 ordinary sampled
positions plus diagnostic cohort rows, the
original 205-game holdout, a repeatedly inspected later 400-game monitor, and
a newly selected 400-game endpoint holdout with 229,868 positions. The latter
was selected by identifiers before candidate fitting, with game/play/target
identities excluded from prior panels. It comes from the same later replay
source, not an independent data-generation process. The fixed temporal summary
uses light-panel checkpoints at 28k/29k/30k.

## Main results

These are equal-game means over two fitted seeds on the new endpoint holdout.
Lower KL and MAE are better; policy KL is teacher-to-model. Tail membership
uses the frozen parent-14 training 99th-percentile KL threshold, not the top 1%
of each evaluation panel. High-clear states offer immediate clearing with an
incoming card of at least 8. Clear mass is predicted probability on those
clearing actions, not tactical success; that subset contains 43 positions from
41 games.
The teacher assigns those clearing actions 62.11% mean probability, well above
all three models.

| Model | KL at 30k | KL at equal time | High-clear mass at 30k | Raw-score MAE at equal time |
| --- | ---: | ---: | ---: | ---: |
| Hierarchical | 0.106055 | 0.105063 | 12.60% | 7.296 |
| Global relational | 0.100657 | 0.100216 | 8.08% | 7.827 |
| Raw flat MLP | 0.129822 | 0.122449 | 6.59% | 7.553 |

**Full attention improves fixed-endpoint later-game policy fit, with costs.**
New-holdout ordinary KL falls 5.09% at equal updates and 4.61% at equal time,
improving in both seeds. The 30k difference is −0.005398, conditional 95%
game-bootstrap interval [−0.005653, −0.005148]. Tail KL also improves at these
endpoints.

The gain is not stable across the preset final window. Original-monitor
ordinary KL rises 4.49% and tail KL 22.15%; later-monitor ordinary KL rises
0.43%, with its interval including zero. Both seeds have the same ordinary-KL
directions. On the same later light panel, attention is worse at 28k and 29k,
then better at 30k; this discrepancy is temporal, not just panel composition.

High-clear KL worsens on the new holdout in both seeds. The mean clear-mass
loss of 4.52 percentage points is mostly seed two: hierarchy gives
8.28%/16.93%, attention 8.34%/7.82%. This is not a uniform two-seed clearing
advantage for the hierarchy. Attention also worsens positive take-to-clear KL
at 30k in both seeds. Equal-time raw-score MAE rises by 0.531 points, with
both seeds worsening; value-MSE differences are small and their conditional
intervals include zero. Full attention does not establish a clearing solution.
On states with a fixed, known opponent score, its equal-time MAE is 4.30 points
versus 2.09 for the hierarchy, also worse in both seeds.

**The raw flat model is cheap but fits these targets poorly.** At equal time,
its new-holdout policy KL remains 16.55% above the hierarchy despite roughly
three times as many updates. From 30k to the time endpoint, its later/new
holdout KL improves about 6% in both seeds, while original-monitor KL and
new-holdout value MSE worsen in both. More fitting helps some objectives,
without yielding a uniformly better model.

## Is the flat comparison handicapped by input scale?

Yes, partly. The raw MLP mixes one-hot cards with larger numeric features before
normalization. A separate diagnostic centers every nonspatial channel using
training-only means and divides by `max(training_population_std, 1)`. It leaves
the learned parameter count, original core initialization, minibatches and
optimizer unchanged. The affine transform adds no representational capacity,
but changes function-space initialization, gradients and effective regularization.

This hypothesis was prompted by the early raw-flat monitoring results. A
two-seed 5k screen improved original policy KL 14.62% and later KL 9.00%, passing
the rule declared before conditioning outcomes. Both exact checkpoints then
continued to 30k. This diagnostic reuses monitoring panels; it never reads the
new endpoint holdout and has no separate equal-time endpoint.

| Flat input recipe, 30k | Original KL | Later KL | Training value MSE | Original value MSE | Later value MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 0.059035 | 0.129990 | 0.178111 | 0.188908 | 0.182745 |
| Fixed training-only scaling | 0.053816 | 0.121713 | 0.153729 | 0.214057 | 0.205015 |

Policy gains persist in both seeds: 8.84% original and 6.37% later. Raw-score
MAE also improves. Yet held-out value error rises 13.31% and 12.19%, while
training-monitor value error falls in both seeds. This is a generalization
regression under the tested recipe, not an overall conditioning fix. Policy KL
also remains above the hierarchy's 0.031609/0.105984 on these same full panels.
The fixed 28k/29k/30k window confirms the tradeoff in both seeds: original/later
policy KL improves 9.08%/4.79%, while value MSE worsens 11.85%/12.51%.

The clearing picture is mixed. Positive take-to-clear KL beats the hierarchy
in both seeds on both panels, but immediate high-clear fit remains much worse;
later high-clear mass is 6.18% versus the hierarchy's 12.12%. This does not
justify dismissing general models, or treating all clearing-related behavior
as one capability. The two conditioned fits add 60,000 updates, bringing the
fresh study total to **eight fits and 364,800 updates**.

## Prediction and search cost

One-thread CPU measurements and MPS learner measurements describe different
operating points. The actual search benchmark runs 192 searches: 32 retained
states, eight per phase, all six 30k models, paired chance seeds, no root noise,
and 128 completed visits each. Model order rotates. These mostly training-set
states support timing, not held-out decision-quality claims.

| Model | MPS ms/update at 30k, mean | CPU forward B1, ms | CPU forward B64, ms | Mean 128-visit search, ms |
| --- | ---: | ---: | ---: | ---: |
| Hierarchical | 44.03 | 0.666 | 14.18 | 113.5 |
| Global relational | 43.24 | 0.669 | 14.99 | 111.1 |
| Raw flat MLP | 14.34 | 0.137 | 0.733 | 42.7 |

Attention has effectively similar measured search cost. The flat model gives
2.66× search throughput; neural-request counts are nearly identical, although
learned policies change some boundary/tree work. No timings were discarded.
Whether extra search at equal wall time compensates for the flat model's weaker
predictions remains untested. CPU batch-256 Adam microbenchmarks also favor the
flat model more strongly than MPS; the main equal-time ranking is specific to
the chosen MPS learner.

## Architecture and training decision

The hierarchy's sharing is useful under this budget, but its prescribed pooling
is not required to obtain competitive policy fit. Full attention's endpoint
gains coexist with weaker score/clearing predictions and unstable temporal
rankings. The flat results show both a real conditioning effect and a substantial
value-generalization problem. These tests do not isolate a single information
bottleneck or establish family-optimal performance.

For the specific clearing objective, the earlier
[allocation experiment](architecture-allocation.md) still makes a small FFN
on contextual column summaries before board pooling the most focused candidate.
It remains an experimental candidate, not a new default. Broadening attention
or widening everything has not earned that decision here.

Allow longer fitting when the fixed monitoring windows justify it, with policy,
clearing, score and value checks together. Earlier rich-model 40k→90k evidence
supports a longer horizon for rare clearing behavior; the new 30k fits do not
test convergence. Conversely, longer raw-flat fitting improves later policy
error while worsening value error, and conditioning makes the training/held-out
value split more pronounced. An automatic increase in online self-play
iterations or replay ratio does not follow from these fixed-replay counts.

## Verification and limits

The 29 main model/contract tests passed. Independent endpoint auditing verified
all six fresh initial states, twelve endpoints, optimizer steps and finite
moments, reconstructed sampling streams, holdout selection, and unchanged
source/input hashes. CPU reloads reproduce MPS metrics to within 9.54e−7 KL,
2.38e−7 value MSE, and 1.01e−5 raw-score points on the audit subset. A separate
3,630-scalar audit confirmed headline arithmetic and seed directions.

All six conditioning tests also passed. Its independent audit recomputed
training-only moments with a different two-pass algorithm, recovered identical
float32 buffers, checked all twelve declared trained checkpoints, reproduced the
screening rule, and verified final CPU reloads against MPS metrics. Source/input
hashes remained unchanged in both studies. Another 2,644-scalar audit confirmed
the conditioning summary arithmetic and seed directions.

Game-bootstrap intervals condition on these two fitted seeds; they do not
measure training-seed population uncertainty or adjust for multiple comparisons.
The timer audit verifies the frozen first-crossing logic and retained timestamps;
timestamps for every previous 100-update block were not saved. One configuration
per family and a common optimization recipe do not establish convergence or
optimal scaling. Thirty thousand updates represent about 3.8 replay-pool
equivalents, not a recommended number of online self-play iterations.

[Compact evidence](evidence/general-architecture-efficiency.json) preserves the
results and provenance. Full local artifacts include the
[main report](../../.runs/diagnostics/general-architecture-20261113/report.md),
[learning curves](../../.runs/diagnostics/general-architecture-20261113/general_results.png),
[first-principles review](../../.runs/diagnostics/general-architecture-20261113/first_principles.md),
[search benchmark](../../.runs/diagnostics/general-architecture-20261113/search_benchmark.json),
and [endpoint audit](../../.runs/diagnostics/general-architecture-20261113/final_audit.json).
The [conditioning review](../../.runs/diagnostics/general-architecture-20261113/conditioning_results_review.md)
and [conditioning audit](../../.runs/diagnostics/general-architecture-20261113/conditioning/final_audit.json)
preserve the separate adaptive diagnostic.
These local probes do not change the production architecture.
