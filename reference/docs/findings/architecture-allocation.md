# Where to add capacity for clearing and search-target learning

**Conclusion, November 13, 2026:** retain the rich 82,748-parameter model as the
supported baseline. Its advantage over the original 9,900-parameter model is
real in the retained imitation experiments, but neither uniform widening to
320k nor the four focused additions tested here earns an unconditional adoption.
The most promising further clearing experiment is a small FFN on contextual
column summaries **before board pooling**. A larger policy scorer fits the
original monitoring panel better but transfers worse to later games.

## What was tested

Both rich82k checkpoints at 90,000 updates were continued for 5,000 updates
under five arms: unchanged control, column FFN, board FFN, global FFN, and policy
MLP. This completed ten fits and **50,000 new updates**, taking 41.6 minutes on
MPS. Each addition contributes approximately 17k parameters. Zero-output residuals
initially preserve the parent function exactly; original weights and Adam moments
are retained, and all weights remain trainable. Within each seed, every arm sees
the identical uniformly sampled minibatch sequence. Objectives and labels are
unchanged; clearing affects evaluation only.

The original pool has 2,012,070 training positions from 4,383 games. Evaluation
uses the original 205-game holdout and a later, evaluation-only 400-game panel.
The primary temporal summary is the fixed mean of the 3k/4k/5k light evaluations;
full original and later-game panels are also measured at the fixed 5k endpoint.
These are repeatedly inspected monitoring panels, not pristine final tests.

## Allocation results

Changes below are relative to the matched continued control, averaged over two
seeds. Negative KL changes improve target imitation. Old denotes the fixed
3k/4k/5k window; later denotes the full 5k endpoint. Clear mass is probability
assigned to clearing actions on high-clear states, not tactical success.

| Addition | Total parameters | Old ordinary KL | Old high-clear KL | Later ordinary KL | Later high-clear KL | Later clear mass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Column FFN | 99,484 | +0.29% | +11.09% | −0.25% | +7.50% | +0.94 pp |
| Board FFN, before pooling | 99,484 | +0.77% | −6.96% | −0.38% | −16.93% | +2.87 pp |
| Global FFN | 99,452 | +0.84% | −2.21% | +2.81% | +0.82% | −2.26 pp |
| Policy scorer | 99,798 | −1.01% | −13.02% | +2.12% | −7.88% | +1.99 pp |

**Board FFN is the clearest targeted candidate.** High-clear KL improves in both
seeds on both panels, and the later clear-mass gain is +2.64/+3.11 percentage
points. The old-window ordinary-KL cost also occurs in both seeds. Later ordinary
and tail effects have opposite seed signs, so their small favorable averages do
not establish general improvement. Raw-score MAE increases by 0.008 points on
the later panel; value MSE changes by +0.000048, with a game-bootstrap interval
including zero. Nonpositive-clear mass error improves in the two-seed average.

**Policy capacity improves original-panel imitation but fails the transfer
check.** Old-window ordinary KL falls 1.01%, tail KL 3.96%, and high-clear KL
13.02%, agreeing across seeds. Later ordinary KL rises 2.12%, tail KL 3.26%,
value MSE 0.000135, and raw-score MAE 0.0245 points, all worsening in both seeds.
The later ordinary-KL difference is +0.002121, conditional game-bootstrap 95%
interval [+0.001990, +0.002247]. The positive take-to-clear subset also worsens
in both seeds on both panels, despite better aggregate draw/take fit. This is
not a consistent improvement in anticipating clears.

Column processing worsens old-window ordinary, tail, and high-clear KL in both
seeds and has the largest CPU inference cost. Global processing does not give
a reliable clearing advantage and increases value error. Neither is a priority
under this screen.

## Why this location, and what remains unresolved

The rich model already supplies incoming-card context to each column. Its
positional scorer receives card, column, and global features; the value head
only receives the pooled global representation. A board FFN can transform
contextual column features before summation, whereas a policy-only branch
primarily increases action-scoring flexibility. These information paths motivate
the tests but do not prove an information bottleneck.

Frozen natural-versus-blocked probes on the existing 42 old and 24 later
high-clear cases show that board FFN raises the before-action predicted win
contrast by 0.24–0.87 percentage points relative to matched continued controls
in every seed/bank combination. Raw-score contrasts also increase. However,
before-action contrasts decrease on the broader
immediate-clear and future-pair cohorts in every combination. This supports a
narrow high-clear response, not better general value representation. Reducing
a forced before/after contrast gap is not a correctness objective.

Earlier actual-game continuations already support a residual clearing-value
deficit: the rich82k90k natural-versus-blocked predicted win contrast is 4.05 pp,
versus 11.60 pp under the explicit frozen-policy continuation and 16.24 pp with
512-visit root search. The new additions do not establish that they fix it.

## Training duration

The completed earlier study supports allowing more optimization time. Much of
the rich-versus-small clearing advantage appeared between 10k and 30k updates.
For rich82k, fixed last-five-checkpoint means from 40k to 90k improve ordinary KL
from 0.029682 to 0.028822, tail KL from 0.348864 to 0.280961, and high-clear mass
from 17.24% to 24.02%. The 320k model still reaches only 11.58% high-clear mass
in the corresponding 90k window, although it sometimes has better ordinary KL
on later games.

Additional fitting is not monotonic generalization. In the new unchanged
controls, 90k→95k lowers full old-holdout ordinary KL from 0.029407 to 0.028331,
but raises later-game KL from 0.094559 to 0.099816, worsening in both seeds.
The control clearing gains are driven by seed one; seed two declines on both
panels. Single endpoints fluctuate considerably. Use fixed checkpoint windows
and later-game monitoring when setting a budget, rather than selecting a lucky
clearing checkpoint. These fixed-replay update counts do not determine an online
replay ratio or number of self-play iterations.

**Next decision:** retain rich82k; prioritize board-before-pooling in a further
focused architecture comparison.
Compare it with the baseline over a longer fixed schedule and evaluate later
games at each checkpoint. A fresh-initialization comparison is needed before
rejecting slow-learning additions or adopting a new default. The intended policy
normalization must be included: these historical parents use `actions`, while
current main defaults to `groups`. Playing strength remains a separate test.

## Cost, verification, and retained evidence

Measured MPS update times are 42.25 ms for control, 44.24 ms for board FFN, and
46.42 ms for policy MLP. One-thread CPU batch-64 forward ratios are 1.031× and
1.012×, respectively, versus 1.141× for column FFN. These short timings do not
measure full search throughput. Comparisons match updates, not compute.

Twenty focused model tests passed. Independent audits verified exact native
parent outputs, inherited Adam, active learned branches, finite tensors, all
sampling histories, heldout-game separation, and unchanged source/data hashes.
They independently reconstructed 672 estimates, 35 paired comparisons, and 36
headline intervals. Intervals resample whole games and condition on the two
fitted seeds; they do not cover training-seed uncertainty or multiple comparisons.
Five thousand updates is only 0.636 additional replay exposures per fit, so this
is a short warm-start screen rather than a fresh architecture factorial.

[Compact evidence](evidence/architecture-allocation.json) preserves measurements,
provenance, and verification. Full local artifacts remain in
[the allocation report](../../.runs/diagnostics/architecture-allocation-20261113/report.md),
[architecture review](../../.runs/diagnostics/architecture-allocation-20261113/architecture_review.md),
[prior-evidence audit](../../.runs/diagnostics/architecture-allocation-20261113/existing_evidence.md),
[allocation figure](../../.runs/diagnostics/architecture-allocation-20261113/allocation_results.png),
and [training-budget figure](../../.runs/diagnostics/architecture-allocation-20261113/training_budget.png).
Production architecture files were not changed by this review.
