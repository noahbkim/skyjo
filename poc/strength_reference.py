"""Status: experimental
Purpose: Fit a descriptive strength graph from completed, matched search512 games.
Promote when: A maintained checkpoint rating panel is introduced.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import typer
from scipy.optimize import minimize
from scipy.special import expit


def read_matches(base: Path):
    matches, strata, hashes, checkpoint_hashes = [], {}, {}, {}
    reference_settings = None
    for suite in [
        "search-faceoffs-20261119",
        "strength-faceoffs-20261121",
        "strength-faceoffs-20261122",
        "native-strength-faceoffs",
    ]:
        summary_path = base / suite / "summary.json"
        hashes[str(summary_path)] = hashlib.sha256(
            summary_path.read_bytes()
        ).hexdigest()
        summary = json.loads(summary_path.read_text())
        assert summary["status"] == "completed"
        for match in summary["matches"]:
            edge = len(matches)
            paths = (
                [base / suite / match["match"]]
                if "match" in match
                else [Path(p) for p in match["completed_batches"]]
            )
            total_credit, total_games = 0.0, 0
            for path in paths:
                protocol_path = path / "protocol.json"
                raw = protocol_path.read_bytes()
                hashes[str(protocol_path)] = hashlib.sha256(raw).hexdigest()
                protocol = json.loads(raw)
                settings = protocol.get("settings", protocol)
                for role in ["variant", "control"]:
                    settings_role = {
                        k: v for k, v in settings[role].items() if k != "checkpoint"
                    }
                    assert settings_role["iterations"] == 512
                    assert settings_role["temperature"] == 0
                    assert settings_role["search"]["dirichlet_epsilon"] == 0
                    if reference_settings is None:
                        reference_settings = settings_role
                    assert settings_role == reference_settings
                game_path = path / "games.jsonl"
                raw = game_path.read_bytes()
                hashes[str(game_path)] = hashlib.sha256(raw).hexdigest()
                pairs = defaultdict(list)
                for game in map(json.loads, raw.splitlines()):
                    scores = dict(zip(game["seats"], game["cumulative_scores"]))
                    margin = scores["control"] - scores["variant"]
                    credit = 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
                    assert game["variant_win_credit"] == credit
                    assert game["control_minus_variant"] == margin
                    pairs[game["seed"]].append(game)
                    for role in ["variant", "control"]:
                        node = match[role]
                        digest = game["checkpoints"][role]["sha256"]
                        assert checkpoint_hashes.setdefault(node, digest) == digest
                pair_values = {}
                for seed, games in pairs.items():
                    assert len(games) == 2
                    assert {tuple(g["seats"]) for g in games} == {
                        ("variant", "control"),
                        ("control", "variant"),
                    }
                    pair_values[seed] = sum(g["variant_win_credit"] for g in games)
                # Shared seeds are jointly resampled across opponents within each batch.
                block = path.name if "completed_batches" in match else "all"
                key = (suite, block)
                seeds = sorted(pair_values)
                stratum = strata.setdefault(key, {"seeds": seeds, "edges": {}})
                assert stratum["seeds"] == seeds
                stratum["edges"][edge] = np.array([pair_values[s] for s in seeds])
                total_games += 2 * len(seeds)
                total_credit += sum(pair_values.values())
            assert total_games == match["paired"]["games"]
            assert (
                abs(total_credit / total_games - match["paired"]["variant_win_credit"])
                < 1e-12
            )
            matches.append(
                {
                    "variant": match["variant"],
                    "control": match["control"],
                    "games": total_games,
                    "win_credit": total_credit / total_games,
                    "source": str(summary_path),
                }
            )
    return matches, strata, hashes, checkpoint_hashes, reference_settings


def fit(design, counts, wins, start=None):
    def objective(theta):
        logits = design @ theta
        loss = np.sum(counts * np.logaddexp(0, logits) - wins * logits)
        gradient = design.T @ (counts * expit(logits) - wins)
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(design.shape[1]) if start is None else start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-20, 20)] * design.shape[1],
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500},
    )
    theta = result.x
    # Refine the likelihood solution when relative objective convergence occurs
    # before the score equations are sufficiently small.
    for _ in range(8):
        gradient = objective(theta)[1]
        if np.max(np.abs(gradient)) < 1e-7:
            break
        probability = expit(design @ theta)
        hessian = design.T @ (
            (counts * probability * (1 - probability))[:, None] * design
        )
        theta = theta - np.linalg.solve(hessian, gradient)
    assert np.max(np.abs(objective(theta)[1])) < 1e-5, result.message
    return theta


def plot_ratings(report, output: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), sharey=True)
    axes_specs = [
        ("checkpoint", 1, "Completed training iterations"),
        ("games", 1000, "Training games (thousands)"),
        ("iteration_hours", 1, "Cumulative training-loop time (hours)"),
    ]
    for ax, (key, divisor, label) in zip(axes, axes_specs):
        for series, color in [("Historical", "#2774ad"), ("Current", "#d76b27")]:
            rows = sorted(
                [r for r in report["ratings"] if r["series"] == series],
                key=lambda r: r["progress"]["checkpoint"],
            )
            x = [r["progress"][key] / divisor for r in rows]
            y = np.array([r["elo"] for r in rows])
            ci = np.array([r["ci95"] for r in rows]).T
            ax.errorbar(
                x,
                y,
                yerr=[y - ci[0], ci[1] - y],
                fmt="o--",
                lw=1.5,
                markersize=4,
                capsize=3,
                color=color,
                label=series,
            )
            for xx, yy, row in zip(x, y, rows):
                ax.annotate(
                    str(row["progress"]["checkpoint"]),
                    (xx, yy),
                    xytext=(4, 7 if series == "Current" else -15),
                    textcoords="offset points",
                    color=color,
                    fontsize=9,
                )
        ax.set_xlabel(label)
        ax.grid(alpha=0.2)
        ax.set_xlim(left=0)
    axes[0].set_ylabel("Estimated relative strength (Elo scale) ↑")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle(
        f"Playing-strength trajectories from {report['games']:,} completed search-512 games",
        fontsize=14,
        y=0.98,
    )
    fig.text(
        0.025,
        0.045,
        "Historical CP5 fixed at 0. Labels are checkpoint numbers. Dashed lines only connect measured checkpoints.\n"
        "Bars: exploratory 95% paired-seed bootstrap; assumes one transitive rating per checkpoint. No monotonic curve imposed.\n"
        "Native actors start at generation16; the new faceoff suite uses native inference. Earlier suites used Python/PyTorch.",
        fontsize=9,
        color="#444",
    )
    fig.tight_layout(rect=(0, 0.18, 1, 0.93))
    for suffix in ["png", "svg"]:
        fig.savefig(output / f"strength-trajectories.{suffix}", dpi=170)
    plt.close(fig)


def analyze(base: Path | None = None, bootstrap: int = 2000) -> dict:
    base = (base or Path(__file__).resolve().parent.parent).resolve()
    output = base / "trajectory-comparison"
    curves = json.loads((output / "comparison.json").read_text())
    matches, strata, hashes, checkpoint_hashes, settings = read_matches(base)
    hashes[str(output / "comparison.json")] = hashlib.sha256(
        (output / "comparison.json").read_bytes()
    ).hexdigest()
    nodes = ["old5"] + sorted(
        {m[k] for m in matches for k in ["variant", "control"]} - {"old5"}
    )
    full_design = np.zeros((len(matches), len(nodes)))
    for i, m in enumerate(matches):
        full_design[i, nodes.index(m["variant"])] = 1
        full_design[i, nodes.index(m["control"])] = -1
    design = full_design[:, 1:]
    assert np.linalg.matrix_rank(design) == len(nodes) - 1
    counts = np.array([m["games"] for m in matches])
    wins = counts * np.array([m["win_credit"] for m in matches])
    theta = fit(design, counts, wins)
    rng = np.random.default_rng(2026112119)
    samples = []
    for _ in range(bootstrap):
        resampled_wins = np.zeros(len(matches))
        for stratum in strata.values():
            n = len(stratum["seeds"])
            indices = rng.integers(n, size=n)
            for edge, credits in stratum["edges"].items():
                resampled_wins[edge] += credits[indices].sum()
        samples.append(np.r_[0, fit(design, counts, resampled_wins, theta)])
    factor = 400 / np.log(10)
    ratings = np.r_[0, theta] * factor
    samples = np.array(samples) * factor
    intervals = np.quantile(samples, [0.025, 0.975], axis=0)
    rows = []
    for i, node in enumerate(nodes):
        series = "Historical" if node.startswith("old") else "Current"
        checkpoint = int(node.removeprefix("old").removeprefix("cp"))
        progress = next(
            p
            for p in curves["series"][series]["checkpoints"]
            if p["checkpoint"] == checkpoint
        )
        rows.append(
            {
                "node": node,
                "series": series,
                "elo": ratings[i],
                "ci95": intervals[:, i].tolist(),
                "progress": progress,
            }
        )
    for match, prediction in zip(matches, expit(design @ theta)):
        match["fitted_win_credit"] = float(prediction)
    report = {
        "method": "Unregularized Bradley-Terry fractional-win likelihood; draws count half. Historical CP5 fixed at zero. No monotonicity or curve smoothing.",
        "uncertainty": f"{bootstrap} bootstrap resamples of whole swapped-seat pairs, jointly across matches sharing seeds within each suite/batch. Conditional on checkpoints and completed time-limited batches; no multiplicity adjustment or training-seed variance.",
        "limitations": [
            "Transitive one-dimensional strength is a modeling assumption.",
            "Historical9/15 and some intermediate current checkpoints each have only one measured opponent.",
            "Historical search128 and cheap-policy tests excluded.",
            "Dashed plot segments are not measured or forecast ratings.",
            "Hours are summed iteration time, not FLOPs or controlled hardware cost.",
        ],
        "games": int(counts.sum()),
        "settings": settings,
        "matches": matches,
        "ratings": rows,
        "input_sha256": hashes,
        "checkpoint_sha256": checkpoint_hashes,
    }
    (output / "strength-ratings.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(output / "strength-bootstrap.npz", nodes=nodes, ratings=samples)
    plot_ratings(report, output)
    for row in rows:
        print(row["node"], round(row["elo"], 1), [round(v, 1) for v in row["ci95"]])
    return report


def main():
    typer.run(analyze)


if __name__ == "__main__":
    main()
