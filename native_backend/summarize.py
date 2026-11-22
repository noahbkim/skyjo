"""Status: experimental. Purpose: Aggregate measured evidence and export figures.
Promote when: this protocol becomes a maintained performance benchmark.
"""

import json
from pathlib import Path

import typer


def summarize():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(__file__).parent
    results = root / "results"
    small = json.loads((results / "main-128.json").read_text())["records"]
    specialized = json.loads((results / "native-all-128.json").read_text())["records"]
    rich = json.loads((results / "rich-128.json").read_text())["records"]
    if (len(small), len(specialized), len(rich)) != (6, 2, 4):
        raise ValueError("Full-game comparisons are not complete")

    def aggregate(rows):
        positions = sum(r["positions"] for r in rows)
        wall = sum(r["wall_seconds"] for r in rows)
        cpu = sum(r["cpu_seconds"] for r in rows)
        return {
            "games": sum(r["games"] for r in rows),
            "positions": positions,
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "positions_per_wall_second": positions / wall,
            "positions_per_cpu_second": positions / cpu,
            "games_per_wall_second": sum(r["games"] for r in rows) / wall,
            "individual_positions_per_second": [
                r["positions_per_second"] for r in rows
            ],
        }

    full = {}
    for label, rows in (("9900", small + specialized), ("99484", rich)):
        full[label] = {}
        for name in dict.fromkeys(r["variant"] for r in rows):
            full[label][name] = aggregate([r for r in rows if r["variant"] == name])
        baseline = full[label]["reference"]
        for row in full[label].values():
            row["wall_throughput_ratio"] = (
                row["positions_per_wall_second"] / baseline["positions_per_wall_second"]
            )
            row["cpu_throughput_ratio"] = (
                row["positions_per_cpu_second"] / baseline["positions_per_cpu_second"]
            )
    fixed = json.loads((results / "positions.json").read_text())
    fixed_summary = []
    for checkpoint in ("checkpoint.pth", "rich-checkpoint.pth"):
        for budget in (32, 128, 512):
            selected = [
                r
                for r in fixed["records"]
                if r["checkpoint"] == checkpoint and r["iterations"] == budget
            ]
            old = [r for r in selected if r["variant"] == "reference"]
            new = [r for r in selected if r["variant"] == "native-all"]
            work = sum(r["roots"] * budget for r in old)
            old_wall = sum(r["wall_seconds"] for r in old)
            new_wall = sum(r["wall_seconds"] for r in new)
            fixed_summary.append(
                {
                    "checkpoint": checkpoint,
                    "iterations": budget,
                    "reference_traversals_per_second": work / old_wall,
                    "native_traversals_per_second": work / new_wall,
                    "wall_ratio": old_wall / new_wall,
                    "cpu_ratio": sum(r["cpu_seconds"] for r in old)
                    / sum(r["cpu_seconds"] for r in new),
                }
            )
    scaling = [
        json.loads((results / f"scaling-{n}/manifest.json").read_text())
        for n in (1, 2, 4)
    ]
    shards = [[r["replay_sha256"] for r in s["records"]] for s in scaling]
    assert shards[0] == shards[1] == shards[2]
    same_replays = all(
        len({r["replay_sha256"] for r in small if r["repeat"] == repeat}) == 1
        for repeat in (0, 1)
    )
    assert same_replays
    report = {
        "full_game": full,
        "fixed_work": fixed_summary,
        "conservative_backends_have_identical_replays": same_replays,
        "scaling_shards_identical": True,
        "scaling": [{k: v for k, v in s.items() if k != "records"} for s in scaling],
    }
    (results / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.35, 1, 1]}
    )
    for ax, key, names, labels in (
        (
            axes[0],
            "9900",
            ["reference", "native", "native-traced", "native-all"],
            ["Current", "+ native\nsearch", "+ frozen\ngraph", "+ native\nevaluator"],
        ),
        (
            axes[1],
            "99484",
            ["reference", "native-all"],
            ["Current", "Native\nsearch + model"],
        ),
    ):
        values = [full[key][n]["positions_per_wall_second"] for n in names]
        colors = ["#8c98a5"] + ["#628ab1"] * (len(names) - 2) + ["#007f70"]
        bars = ax.bar(labels, values, color=colors, width=0.65)
        for bar, name, value in zip(bars, names, values, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(values) * 0.035,
                f"{value:.1f}",
                ha="center",
                fontweight="bold",
            )
            if name != "reference":
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value / 2,
                    f"{full[key][name]['wall_throughput_ratio']:.1f}×",
                    ha="center",
                    color="white",
                    fontweight="bold",
                )
        ax.set_ylim(0, max(values) * 1.22)
        ax.set_ylabel("Training positions / second")
        ax.set_title(f"{int(key):,} parameters · one process", fontweight="bold")
    ax = axes[2]
    values = [s["positions_per_second"] for s in scaling]
    ax.plot([1, 2, 4], values, marker="o", color="#007f70", linewidth=2.5)
    for x, y in zip([1, 2, 4], values, strict=True):
        ax.annotate(
            f"{y:.0f}",
            (x, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Training positions / second")
    ax.set_ylim(0, max(values) * 1.2)
    ax.set_title("9,900 parameters · process scaling", fontweight="bold")
    fig.suptitle(
        "Self-play throughput on Apple M1 Pro", fontsize=17, fontweight="bold", y=0.98
    )
    fig.text(
        0.5,
        0.88,
        "128 traversals per decision · complete games, training targets and replay writes",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.015,
        "Shared machine with active experiments. Two full-game seeds; scaling includes startup and uses fixed 8-game shards.\nNative evaluator differs numerically by about 10⁻⁶; trajectories can diverge. No training-strength claim.",
        ha="center",
        fontsize=9,
        color="#45505b",
    )
    fig.subplots_adjust(top=0.77, bottom=0.25, wspace=0.38)
    fig.savefig(results / "throughput.png", dpi=180)
    fig.savefig(results / "throughput.svg")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    typer.run(summarize)
