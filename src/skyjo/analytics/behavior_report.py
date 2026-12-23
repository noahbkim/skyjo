"""Readable report and figures for the offline checkpoint behavior probes."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from skyjo.engine import game


def _label(name):
    match = re.fullmatch(r"(historical|student)(\d+)", name, re.IGNORECASE)
    return f"{match[1].title()} CP{match[2]}" if match else name


def _table(headers, body):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"

    return "\n".join(
        [line(headers), line(["---"] * len(headers)), *(line(row) for row in body)]
    )


def _cell(summary, family, metric, **tags):
    cells = [
        c
        for c in summary
        if c["family"] == family
        and c["metric"] == metric
        and all(c["tags"].get(k) == v for k, v in tags.items())
        and c["value"] is not None
    ]
    if not cells:
        return np.nan
    return float(
        np.average([c["value"] for c in cells], weights=[c["n"] for c in cells])
    )


def _pct(value):
    return f"{value * 100:.1f}%" if np.isfinite(value) else "—"


def _signed(value):
    return f"{value * 100:+.1f}"


def _change(contrasts, family, comparison):
    selected = [
        r for r in contrasts if r["family"] == family and r["comparison"] == comparison
    ]
    return np.mean([[r["delta"], r["total_variation"]] for r in selected], axis=0)


def _styles(models):
    from matplotlib import colormaps

    colors = colormaps["tab10"].colors
    return {
        m: {
            "color": colors[i % len(colors)],
            "linestyle": "--" if m.startswith("historical") else "-",
            "marker": ("o", "s", "^", "D", "v", "X", "P")[i % 7],
            "markersize": 3.5,
            "linewidth": 1.6,
            "label": _label(m),
        }
        for i, m in enumerate(models)
    }


def _decorate(ax, title, xlabel, ylabel):
    ax.set(
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        ylim=(-3, 103),
        yticks=[0, 25, 50, 75, 100],
    )
    ax.grid(axis="y", color="#dbe1e5", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def _draw_curves(output, summaries, styles):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 11.5), layout="constrained")
    axes = fig.subplots(3, 2)
    panels = [
        (
            "build",
            "build_joint",
            "buried",
            [0, 2, 5, 8],
            {},
            "Starting a pair",
            "Matching copies buried",
            "Take and build (%)",
        ),
        (
            "abandon",
            "break_pair",
            "incoming",
            [2, 11],
            {},
            "Breaking an existing pair",
            "Nonmatching card drawn",
            "Replace a pair member (%)",
        ),
        (
            "opening",
            "below",
            "first_card",
            range(-2, 13),
            {"chooser": "first"},
            "Opening · first chooser",
            "Own first card",
            "Flip below (%)",
        ),
        (
            "opening",
            "below",
            "first_card",
            range(-2, 13),
            {"chooser": "second"},
            "Opening · second chooser",
            "Own first card",
            "Flip below (%)",
        ),
        (
            "draw",
            "keep",
            "incoming",
            range(-2, 13),
            {},
            "Keeping a blind draw",
            "Card drawn",
            "Keep (%)",
        ),
        (
            "score_build",
            "build_joint",
            "standing",
            ["ahead", "tied", "behind"],
            {"maximum": 90},
            "Starting a pair near game end",
            "Actor standing at maximum score 90",
            "Take and build (%)",
        ),
    ]
    for ax, (family, metric, dimension, levels, fixed, title, xlabel, ylabel) in zip(
        axes.flat, panels, strict=True
    ):
        for model, summary in summaries.items():
            values = [
                _cell(summary, family, metric, **fixed, **{dimension: level})
                for level in levels
            ]
            ax.plot(list(levels), np.multiply(values, 100), **styles[model])
        _decorate(ax, title, xlabel, ylabel)
        if family != "draw":
            values = np.concatenate([line.get_ydata() for line in ax.lines])
            upper = min(100, max(10, np.ceil((values.max() + 1) / 10) * 10))
            ax.set_ylim(0, upper)
            ax.set_yticks(np.linspace(0, upper, 6))
        if len(levels) < 5:
            ax.set_xticks(list(levels))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=min(4, len(labels)),
        frameon=False,
    )
    fig.savefig(output / "behavior-curves.png", dpi=140)


def _pairs(items):
    return sorted(
        (r for r in items if r["family"] == "replay" and r["tags"]["stage"] == "pair"),
        key=lambda r: r["tags"]["frame"],
    )


def _recorded_group(row):
    tags = row["tags"]
    groups = tags["recorded_search"]["groups"]
    selected = next(g for g in groups if tags["recorded_action"] in g["actions"])
    return selected, sum(g["visits"] for g in groups)


def _draw_replay(output, rows, styles):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(14.5, 8.4), layout="constrained")
    axes = fig.subplots(2, 2)
    fixed, actual = axes[0, 0], axes[1, 1]
    game_rows = _pairs(next(iter(rows.values())))
    turns = [r["tags"]["turn"] for r in game_rows]
    panels = (
        ("break_pair", "Replace one of the eights"),
        ("flip", "Discard and flip"),
        ("elsewhere", "Place the 12 elsewhere"),
    )
    for ax, (event, title) in zip(axes.flat[:3], panels, strict=True):
        for model, items in rows.items():
            ax.plot(
                turns,
                [100 * r["metrics"][event] for r in _pairs(items)],
                **styles[model],
            )
        _decorate(
            ax, title + " · fixed draw 12", "Engine turn", "Policy probability (%)"
        )
        ax.set_xticks(turns)
    observed, priors = [], []
    breaking_actions = {game.MASK_REPLACE, game.MASK_REPLACE + game.COLUMN_COUNT}
    for r in game_rows:
        groups = r["tags"]["recorded_search"]["groups"]
        breakers = [g for g in groups if breaking_actions.intersection(g["actions"])]
        priors.append(100 * sum(g["prior"] for g in breakers))
        observed.append(
            100 * sum(g["visits"] for g in breakers) / sum(g["visits"] for g in groups)
        )
    actual.plot(
        turns, priors, "o--", color="#8c5f25", label="Recorded policy", markersize=4
    )
    actual.plot(
        turns,
        observed,
        "s-",
        color="#263e62",
        label="Recorded search visits",
        markersize=4,
    )
    _decorate(
        actual,
        "Original student CP13 game · actual offers",
        "Engine turn and recorded card",
        "Break the eights (%)",
    )
    labels = [
        f"{turn}\n{'drew' if r['tags']['observed_source'] == 'draw' else 'took'} {r['tags']['observed_offer']}"
        for turn, r in zip(turns, game_rows, strict=True)
    ]
    actual.set_xticks(turns, labels, fontsize=8)
    actual.legend(loc="upper left", frameon=False)
    first_exposed = next(
        (i for i, r in enumerate(game_rows) if r["tags"]["third"] != "hidden"), None
    )
    if first_exposed is not None:
        x = turns[first_exposed]
        boundary = (turns[first_exposed - 1] + x) / 2 if first_exposed else x
        for ax in axes.flat:
            ax.axvspan(
                boundary, turns[-1] + 0.5, color="#9bbab0", alpha=0.15, zorder=-1
            )
        fixed.text(
            x + 0.5,
            97,
            "Third slot shows " + game_rows[first_exposed]["tags"]["third"],
            ha="right",
            va="top",
            fontsize=9,
        )
    handles, legends = fixed.get_legend_handles_labels()
    fig.legend(
        handles,
        legends,
        loc="outside lower center",
        ncols=min(4, len(legends)),
        frameon=False,
    )
    fig.savefig(output / "eight-pair-replay.png", dpi=140)


def _replay_section(rows, search_rows):
    reference = next(iter(rows.values()))
    original = sorted(
        (r for r in reference if r["family"] == "replay"),
        key=lambda r: r["tags"]["frame"],
    )
    targets = _pairs(reference)
    key_indices = (
        0,
        next(i for i, r in enumerate(targets) if r["tags"]["third"] != "hidden") - 1,
        len(targets) - 1,
    )
    panel = []
    for name, items in rows.items():
        replay = {r["tags"]["stage"]: r for r in items if r["family"] == "replay"}
        take, place = (
            replay["take"]["metrics"]["take"],
            replay["create_pair"]["metrics"]["make_pair"],
        )
        pair = _pairs(items)
        panel.append(
            [
                _label(name),
                _pct(take),
                _pct(place),
                _pct(take * place),
                *(_pct(pair[i]["metrics"]["break_pair"]) for i in key_indices),
            ]
        )
    recorded = []
    for row in original:
        tags = row["tags"]
        selected, total = _recorded_group(row)
        action = (
            game.get_action_name(tags["recorded_action"])
            .replace("row: ", "r")
            .replace("column: ", "c")
            .lower()
        )
        q = selected["q"]
        recorded.append(
            [
                tags["frame"],
                tags["turn"],
                f"{tags['observed_source']} {tags['observed_offer']}",
                tags["own_hidden"],
                tags["third"],
                action,
                _pct(selected["prior"]),
                f"{selected['visits']}/{total}",
                "—" if q is None else _pct(q),
            ]
        )
    counts = defaultdict(list)
    for trial in search_rows:
        if trial["id"] == targets[-1]["id"]:
            counts[trial["model"]].append(trial["events"]["break_pair"]["selected"])
    comparisons = [
        f"{_label(model)} broke the pair in {sum(selected)}/{len(selected)} fresh searches"
        for model, selected in counts.items()
    ]
    return [
        "## The recorded pair of eights",
        (
            "The first two decisions reproduce taking the offered eight and placing it beside the first. "
            "At each later decision, the board comes from the original game and the blind draw is fixed at 12. "
            "These snapshots follow the recorded game even when a model would choose a different move. "
            "Shading starts when the third slot first shows six. Both players still have two hidden cards. "
            "The opponent also replaced a visible nine with a zero between the final two snapshots."
        ),
        "![Three possible responses to a fixed 12 and pair breaking on the original offers](eight-pair-replay.png)",
        *(
            ["On the final board, " + " and ".join(comparisons) + "."]
            if comparisons
            else []
        ),
        _table(
            [
                "Model",
                "Take 8",
                "Place beside 8 given take",
                "Take and pair",
                *(f"Break, turn {targets[i]['tags']['turn']}" for i in key_indices),
            ],
            panel,
        ),
        "### Original game · recorded student CP13 search",
        (
            "These are the saved search statistics on each original offer. Prior, visits, and action value Q belong "
            "to the selected symmetry group. Row and column indices start at zero."
        ),
        _table(
            [
                "Frame",
                "Turn",
                "Actual offer",
                "Hidden",
                "Third slot",
                "Actual move",
                "Prior",
                "Visits",
                "Q",
            ],
            recorded,
        ),
    ]


def _core_section(summaries):
    means, breakup, draw = [], [], []
    for name, s in summaries.items():
        means.append(
            [
                _label(name),
                *(
                    _pct(_cell(s, "build", k))
                    for k in ("take", "place_pair", "build_joint")
                ),
                _pct(_cell(s, "abandon", "break_pair")),
                *(
                    _pct(_cell(s, "opening", "below", chooser=c))
                    for c in ("first", "second")
                ),
                *(_pct(_cell(s, "draw", "keep", incoming=i)) for i in (2, 3, 4)),
            ]
        )
        for incoming in (2, 11):
            breakup.append(
                [
                    _label(name),
                    incoming,
                    *(
                        _pct(
                            _cell(
                                s,
                                "abandon",
                                "break_pair",
                                incoming=incoming,
                                third=t,
                                own_hidden=n,
                            )
                        )
                        for t in ("hidden", "visible")
                        for n in (2, 6)
                    ),
                ]
            )
        for incoming in (2, 3, 4):
            draw.append(
                [
                    _label(name),
                    incoming,
                    *(
                        _pct(_cell(s, "draw", metric, incoming=incoming))
                        for metric in (
                            "keep",
                            "greedy_keep",
                            "keep_visible",
                            "keep_hidden",
                            "keep_clear",
                            "clear_given_keep",
                        )
                    ),
                ]
            )
    return [
        "## Controlled decisions",
        (
            "Percentages are raw policy mass unless a column specifies greedy choice or search visits. The means "
            "give equal weight to each position at the indicated setting."
        ),
        "![Controlled behavioral response curves](behavior-curves.png)",
        _table(
            [
                "Model",
                "Take",
                "Place pair given take",
                "Take and build",
                "Break pair",
                "Below, first",
                "Below, second",
                "Keep 2",
                "Keep 3",
                "Keep 4",
            ],
            means,
        ),
        (
            "The build curve combines ranks eight and ten. Each point pairs the same board with the same total unseen "
            "count and the same total number of discards. Compensating with the next higher or lower rank keeps the "
            "deck valid. The joint probability multiplies taking the discard by placing it to build the pair. "
            "Both opening curves cover every own first card from −2 to 12. Right receives the remaining probability."
        ),
        "### Breaking a pair on independent boards",
        (
            "Each cell averages the probability of replacing one of the two matching cards across ranks eight and ten. "
            "Column headings identify the pair’s third slot and the number of hidden cards on the acting board."
        ),
        _table(
            [
                "Model",
                "Draw",
                "Hidden third · 2",
                "Hidden third · 6",
                "Visible third · 2",
                "Visible third · 6",
            ],
            breakup,
        ),
        "### What happens to a drawn two, three, or four",
        (
            "Each rank is offered to the same 32 recorded boards. Greedy keep counts boards where the favored legal "
            "action group kept the card. Visible and hidden give the unconditional probabilities of keeping onto "
            "each type of slot. An immediate clear can occur in either type."
        ),
        _table(
            [
                "Model",
                "Draw",
                "Keep",
                "Greedy keep",
                "Keep visible",
                "Keep hidden",
                "Keep and clear",
                "Clear given keep",
            ],
            draw,
        ),
    ]


def _score_section(score_rows):
    rows = []
    for name, items in score_rows.items():
        for family, metric in (("score_build", "Build"), ("score_abandon", "Break")):
            for contrast, label in (
                ("behind_minus_ahead_30", "Behind − ahead at 30"),
                ("behind_minus_ahead_90", "Behind − ahead at 90"),
                ("late_minus_early_behind", "90 − 30 when behind"),
            ):
                delta, variation = _change(items, family, contrast)
                rows.append(
                    [
                        _label(name),
                        metric,
                        label,
                        _signed(delta),
                        f"{100 * variation:.1f}",
                    ]
                )
    return [
        "## Changing the score with the board fixed",
        (
            "The higher cumulative total is either 30 or 90. The actor leads or trails by 20, or the players are tied. "
            "Each contrast averages paired differences over two board layouts. Δ is the change in the probability of "
            "the named action. Total variation measures how much probability moves across the entire legal move "
            "distribution. The build distribution includes placements after taking. Both columns use percentage points."
        ),
        _table(
            ["Model", "Action", "Score comparison", "Δ (pp)", "Total variation (pp)"],
            rows,
        ),
    ]


def _highlights(summaries, rows, scores):
    notes = []
    if {"historical37", "student11"} <= summaries.keys():
        details = []
        for name in ("historical37", "student11"):
            s = summaries[name]
            high, low = (
                _cell(s, "build", "build_joint", rank=10, buried=b) for b in (0, 8)
            )
            details.append(f"{_label(name)} moves from {_pct(high)} to {_pct(low)}")
        notes.append(
            "At matched added training games, "
            + " and ".join(details)
            + " for taking and building tens as buried copies increase from zero to eight."
        )
        changes = [
            _change(scores[n], "score_build", "behind_minus_ahead_90")
            for n in ("historical37", "student11")
        ]
        notes.append(
            f"At a maximum score of 90, moving from ahead to behind changes pair building by "
            f"{_signed(changes[0][0])} pp for historical CP37 and {_signed(changes[1][0])} pp for student CP11. "
            f"The entire move distribution shifts by {_pct(changes[0][1])} and {_pct(changes[1][1])} in total variation."
        )
    if "student13" in rows:
        pair = _pairs(rows["student13"])
        s = summaries["student13"]
        keep = [_pct(_cell(s, "draw", "keep", incoming=i)) for i in (2, 3, 4)]
        notes.append(
            f"Student CP13 assigns {_pct(pair[0]['metrics']['break_pair'])} to breaking the eights "
            f"on the first fixed-12 board and {_pct(pair[-1]['metrics']['break_pair'])} on the final one. "
            f"On the independent draw panel it keeps twos, threes, and fours with probabilities {', '.join(keep)} respectively."
        )
    if all(_cell(s, "opening", "greedy_below") == 0 for s in summaries.values()):
        notes.append(
            "Every checkpoint chose right on every opening board under greedy play. The opening curves "
            "show how much probability each still assigned to flipping below."
        )
    return (
        []
        if not notes
        else ["## Checkpoint comparisons", "\n".join("- " + n for n in notes)]
    )


def _exact_section(rows, search_rows):
    body = []
    for model, items in rows.items():
        for row in sorted(
            (r for r in items if r["family"] == "exact"),
            key=lambda r: r["tags"]["buried"],
        ):
            tags, p = row["tags"], row["tags"]["exact_win"]
            flip = game.MASK_FLIP + 2 * game.COLUMN_COUNT
            trials = [
                r for r in search_rows if r["model"] == model and r["id"] == row["id"]
            ]
            groups = [
                next(g for g in t["groups"] if flip in g["actions"]) for t in trials
            ]
            q = [g["q"] for g in groups if g["q"] is not None and g["visits"] > 0]
            visits = sum(g["visits"] for g in groups)
            odds = f"{tags['remaining']}/{tags['unseen']} ({_pct(p)})"
            mass = row["metrics"]["flip_to_win"]
            body.append(
                [
                    _label(model),
                    tags["buried"],
                    odds,
                    _pct(mass),
                    _pct(mass * p),
                    _pct(row["actor_value"]),
                    _pct(max(0.0, row["actor_value"] - p)),
                    _pct(np.mean(q)) if q else "—",
                    f"{visits} / {len(q)}" if groups else "—",
                ]
            )
    return [
        "## An exact test of conditional odds",
        (
            "When a ten remains, only discarding the drawn 12 and revealing the hidden slot beneath two tens can win. "
            "A ten wins and every other card loses. With all eight buried, every action loses. Enumerating all legal actions "
            "and all unseen ranks gives the exact flip value and an attainable position value between zero "
            "and that ceiling. Multiplying policy mass on the flip by its exact value gives the win chance "
            "of playing that policy. Excess is the positive amount by which the model’s value exceeds the ceiling."
        ),
        _table(
            [
                "Model",
                "Buried tens",
                "Exact flip Q",
                "Policy flip",
                "Policy win",
                "Model value",
                "Excess",
                "Search flip Q",
                "Flip visits / seeds visited",
            ],
            body,
        ),
        (
            "Search flip Q averages the available per-seed estimates. The final column gives total visits "
            "to the flip across seeds and the number of seeds with a visited estimate. A dash indicates unavailable search data."
        ),
    ]


def _short_move(action):
    if action < game.MASK_FLIP:
        return {
            game.MASK_FLIP_SECOND_BELOW: "below",
            game.MASK_FLIP_SECOND_RIGHT: "right",
            game.MASK_DRAW: "draw",
            game.MASK_TAKE: "take",
        }[action]
    replace_card = action >= game.MASK_REPLACE
    offset = game.MASK_REPLACE if replace_card else game.MASK_FLIP
    row, col = divmod(action - offset, game.COLUMN_COUNT)
    return f"{'replace' if replace_card else 'flip'} r{row}c{col}"


def _search_section(rows, trials):
    if not trials:
        return []
    by_id = {(name, row["id"]): row for name, items in rows.items() for row in items}
    panel = defaultdict(list)
    for trial in trials:
        row = by_id[trial["model"], trial["id"]]
        family = trial["family"]
        if trial["stage"] == "after_take":
            event = "place_pair"
            prediction = row["after_take"]
        else:
            event = {
                "build": "take",
                "abandon": "break_pair",
                "score_build": "take",
                "score_abandon": "break_pair",
                "exact": "flip_to_win",
                "opening": "below",
                "draw": "keep",
            }.get(family)
            if family == "replay":
                event = {
                    "take": "take",
                    "create_pair": "make_pair",
                    "pair": "break_pair",
                }[row["tags"]["stage"]]
            prediction = row
        raw = prediction["choice"]
        chosen_group = next(g for g in trial["groups"] if g["selected"])
        panel[trial["model"], family, event].append(
            (trial, raw, raw not in chosen_group["actions"])
        )
    records = []
    for (model, family, event), tests in sorted(panel.items()):
        prior = np.mean([t["events"][event]["prior"] for t, _, _ in tests])
        visits = np.mean([t["events"][event]["visit_share"] for t, _, _ in tests])
        selections = sum(t["events"][event]["selected"] for t, _, _ in tests)
        changes = [(t, raw) for t, raw, different in tests if different]
        sample = "—"
        if changes:
            counts = defaultdict(int)
            for t, raw in changes:
                counts[t["id"], raw, t["selected"]] += 1
            (case_id, raw, searched), count = max(counts.items(), key=lambda kv: kv[1])
            sample = f"{case_id} · {_short_move(raw)} → {_short_move(searched)} ({count} seeds)"
        records.append(
            [
                _label(model),
                family.replace("_", " "),
                event.replace("_", " "),
                len(tests),
                _pct(prior),
                _pct(visits),
                selections,
                len(changes),
                sample,
            ]
        )
    return [
        "## Where search changes decisions",
        (
            "Each selected root and after-take placement gets a fresh tree at 512 iterations for each of four seeds. "
            "Prior and visits average the indicated event’s probability mass. Selected counts trials where search "
            "chose the event. Changed counts trials where the selected action group differs from the raw greedy group. "
            "The last column shows the most frequent such switch within a single position. A changed destination can "
            "leave the broader event unchanged."
        ),
        _table(
            [
                "Model",
                "Family",
                "Event",
                "Trials",
                "Prior",
                "Visits",
                "Selected",
                "Changed",
                "Example switch",
            ],
            records,
        ),
    ]


def write_report(
    output: Path,
    summaries: dict[str, list[dict]],
    rows: dict[str, list[dict]],
    score_rows: dict[str, list[dict]],
    search_rows: list[dict],
) -> None:
    """Write a standalone report and two figures for the fixed checkpoint panel."""
    styles = _styles(summaries)
    _draw_curves(output, summaries, styles)
    _draw_replay(output, rows, styles)
    case_count = len(next(iter(rows.values())))
    sections = [
        "# Skyjo checkpoint behavior probes",
        (
            f"{len(rows)} checkpoint{'s' if len(rows) != 1 else ''} evaluated on the same {case_count:,} two-player "
            "positions. The controlled comparisons show how a checkpoint responds when a player sees a different "
            "card, distribution of unseen cards, or cumulative score. They measure behavior on this panel. "
            "Full-game win rates require separate matches."
        ),
        *_highlights(summaries, rows, score_rows),
        *_replay_section(rows, search_rows),
        *_core_section(summaries),
        *_score_section(score_rows),
        *_exact_section(rows, search_rows),
        *_search_section(rows, search_rows),
        "## Reproducing the comparison",
        (
            "The manifest identifies the checkpoints, suite, and search settings. The saved positions, complete policies, "
            "search groups, and score contrasts support independent inspection. "
            "[Manifest](manifest.json) · [Positions](positions.jsonl) · [Policies](policy.jsonl) · "
            "[Search trials](search.jsonl) · [Grouped means](summary.json) · [Score contrasts](score-contrasts.json) · "
            "[Checkpoint differences](checkpoint-differences.jsonl)"
        ),
    ]
    (output / "report.md").write_text("\n\n".join(sections) + "\n")
