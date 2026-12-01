"""Static figures and a concise report for the offline grid comparison."""

import numpy as np


def write_report(root, report, models, selection, predict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = tuple(dict.fromkeys(row["kind"] for row in report["test_averages"]))
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for kind in kinds:
        rows = [r for r in report["test_averages"] if r["kind"] == kind]
        ax.plot(
            [r["training_games"] for r in rows],
            [r["value_mse"] for r in rows],
            "o-",
            label=kind,
        )
    ax.axhline(
        report["uniform"]["value_mse"],
        color="gray",
        linestyle=":",
        label="50% reference",
    )
    ax.set(
        xscale="log",
        xlabel="Training games (fixed validation set)",
        ylabel="Held-out value MSE",
        title="Later-iteration prediction: mean errors across seeds",
    )
    ax.legend()
    fig.savefig(root / "learning-curves.png", dpi=160)
    plt.close(fig)

    full = selection["full_training_games"]
    representatives = [
        min(
            (
                r
                for r in report["models"]
                if r["kind"] == kind and r["training_games"] == full
            ),
            key=lambda r: r["seed"],
        )
        for kind in kinds
    ]
    axis = np.linspace(-10, 99, 160)
    opponent, starter = np.meshgrid(axis, axis)
    scores = np.column_stack((starter.ravel(), opponent.ravel()))
    fig, axes = plt.subplots(
        1, 4, figsize=(15, 4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, entry in zip(axes, representatives, strict=True):
        surface = predict(models[entry["id"]], scores)[:, 0].reshape(starter.shape)
        mesh = ax.pcolormesh(
            opponent, starter, surface, vmin=0, vmax=1, shading="auto", cmap="viridis"
        )
        ax.set(title=entry["kind"], xlabel="Other player's score")
    axes[0].set_ylabel("Next starter's score")
    fig.colorbar(mesh, ax=axes, label="Next starter's win credit")
    fig.suptitle(
        f"Full-data surfaces, seed {representatives[0]['seed']} (no test fitting)"
    )
    fig.savefig(root / "probability-surfaces.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    for entry in representatives:
        bins = [b for b in entry["metrics"]["calibration"] if b["count"]]
        ax.plot(
            [b["mean_prediction"] for b in bins],
            [b["observed_win_credit"] for b in bins],
            "o-",
            label=entry["kind"],
        )
    ax.set(
        xlabel="Predicted win credit",
        ylabel="Observed win credit",
        xlim=(0, 1),
        ylim=(0, 1),
        title=f"Held-out calibration, full data, seed {representatives[0]['seed']}",
    )
    ax.legend()
    fig.savefig(root / "calibration.png", dpi=160)
    plt.close(fig)

    lines = [
        "# Offline monotonic boundary comparison",
        "",
        (
            "Predict eventual winner credit from cumulative scores in next-starter order. "
            "All selections were saved before test evaluation. Games remain within one chronological partition."
        ),
        "",
        "| Partition | Games | Boundaries |",
        "| --- | ---: | ---: |",
    ]
    for name, counts in report["splits"].items():
        lines.append(f"| {name} | {counts['games']:,} | {counts['boundaries']:,} |")
    lines += [
        "",
        "## Full-data test",
        "",
        "| Model | MSE | Brier | Cross-entropy | ECE | Parameters |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["test_averages"]:
        if row["training_games"] == full:
            entry = next(r for r in representatives if r["kind"] == row["kind"])
            lines.append(
                f"| {row['kind']} | {row['value_mse']:.6f} | {row['brier_score']:.6f} | {row['cross_entropy']:.6f} | {row['ece']:.6f} | {entry['parameter_count']} |"
            )
    lines += [
        "",
        f"Constant 50% MSE: {report['uniform']['value_mse']:.6f}. Validation selected **{selection['primary_baseline']}** as the existing baseline.",
        "",
        "## Prespecified comparisons",
        "",
        "Negative differences favor the monotonic grid. Two 97.5% marginal intervals allocate error across the two primary comparisons.",
        "",
    ]
    for name, comparison in report["primary_comparisons"].items():
        low, high = comparison["ci97_5"]
        conclusion = (
            "Favors the monotonic grid."
            if high < 0
            else "Favors the comparator."
            if low > 0
            else "Unresolved; the interval includes zero."
        )
        lines.append(
            f"- {name}: **{comparison['mean']:+.6f}**, interval **[{low:+.6f}, {high:+.6f}]**. {conclusion}"
        )
    lines += [
        "",
        "## Data efficiency and diagnostics",
        "",
        "Learning curves are descriptive and use the same validation/test games at every size. Seed means average model errors, not ensemble predictions.",
        "",
        "| Training games | Logistic MSE | MLP MSE | Grid MSE | Monotonic MSE |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for count in sorted({r["training_games"] for r in report["test_averages"]}):
        values = {
            r["kind"]: r["value_mse"]
            for r in report["test_averages"]
            if r["training_games"] == count
        }
        lines.append(
            f"| {count:,} | " + " | ".join(f"{values[k]:.6f}" for k in kinds) + " |"
        )
    capped = [
        r["id"]
        for r in report["models"]
        if r["diagnostics"].get("still_improving_at_limit")
    ]
    lines += [
        "",
        f"Test rows outside the grid domain: **{report['clamped_test_rows']}** ({report['clamped_test_fraction']:.2%}).",
        "",
        f"Baseline fits with their best validation value at the update limit: {', '.join(capped) if capped else 'none'}.",
        "",
        "Selected smoothing, all fit diagnostics, conditional calibration/errors (near-threshold combinations, gap bands, negative scores, and test iterations), and fitting times are in [results.json](results.json). Complete candidate work is in [candidates.jsonl](candidates.jsonl).",
        "",
        "![Learning curves](learning-curves.png)",
        "",
        "![Probability surfaces](probability-surfaces.png)",
        "",
        "![Calibration](calibration.png)",
        "",
        "## Interpretation limits",
        "",
        report["limits"],
        "",
        "Lower boundary prediction error supports a subsequent training-target experiment; this comparison does not establish improved board-network learning or gameplay. There was no automatic integration.",
        "",
        "Artifacts: [selection](selection.json), [split](split.json), [nested subsets](subsets.json), [sources](sources.json), [predictions](predictions.npz), plus `checkpoints/`, `source/`, and `curves.jsonl`.",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines))
