"""Move-level endgame measures, with uncertainty over whole source deals."""

import numpy as np


def mean_by_deal(values, deals):
    """Position-weighted means and pointwise 95% whole-deal percentile intervals."""
    values = np.asarray(values, dtype=float)
    unique, groups = np.unique(deals, return_inverse=True)
    sizes = np.bincount(groups)
    sums = np.zeros((len(unique), values.shape[1]))
    np.add.at(sums, groups, values)
    rng = np.random.default_rng(20261208)
    samples = []
    for _ in range(40):
        draw = rng.integers(len(unique), size=(250, len(unique)))
        samples.append(sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)[:, None])
    low, high = np.quantile(np.concatenate(samples), (0.025, 0.975), axis=0)
    return [
        {"mean": float(m), "ci95": [float(l), float(h)]}
        for m, l, h in zip(values.mean(axis=0), low, high, strict=True)
    ]


def phase_rows(rows, phase):
    if phase == "placement":
        return [r for r in rows if r["phase"].startswith("place_after_")]
    return [r for r in rows if r["phase"] == phase]


def summarize(rows):
    result = {}
    metrics = (
        "raw_regret_pp",
        "search_regret_pp",
        "raw_optimal_fraction",
        "search_optimal_fraction",
    )
    for phase in ("placement", "draw_or_take", "place_after_draw", "place_after_take"):
        phase_set = phase_rows(rows, phase)
        result[phase] = {}
        for name, selected in (
            ("all", phase_set),
            ("consequential", [r for r in phase_set if r["choice_matters"]]),
        ):
            if selected:
                deals = [r["deal_seed"] for r in selected]
                measures = mean_by_deal(
                    [[r[k] for k in metrics] for r in selected], deals
                )
                result[phase][name] = {
                    "positions": len(selected),
                    "deals": len(set(deals)),
                    **dict(zip(metrics, measures, strict=True)),
                }
    return result
