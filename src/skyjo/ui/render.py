"""Presentation of fixed seats and renderer-independent diagnostics."""

from dataclasses import dataclass, replace

from rich import box
from rich.cells import cell_len
from rich.console import Group
from rich.table import Table
from rich.text import Text

from skyjo.engine import game as sj
from skyjo.simulation.decisions import DiagnosticSection, policy_section

PHASES = (
    "Reveal second card",
    "Draw or take",
    "Discard and flip, or replace",
    "Replace with taken card",
)


def card_text(card):
    if card == sj.FINGER_HIDDEN:
        return "?"
    if card == sj.FINGER_CLEARED:
        return "·"
    return str(card - 2)


def card_style(card):
    if card >= sj.FINGER_HIDDEN:
        return "dim"
    if card < sj.CARD_0:
        return "bold #4c8dff"
    if card == sj.CARD_0:
        return "bold #7dd3fc"
    if card <= sj.CARD_P4:
        return "bold #4ade80"
    if card <= sj.CARD_P8:
        return "bold #facc15"
    return "bold #f87171"


def current_card(state):
    phase = sj.get_action(state)
    label, instruction = (
        ("DRAWN CARD", "Replace a card, or discard and flip")
        if phase == sj.ACTION_FLIP_OR_REPLACE
        else ("TAKEN FROM DISCARD", "Choose a card to replace")
        if phase == sj.ACTION_REPLACE
        else (
            "DISCARD",
            "Reveal your second card first"
            if phase == sj.ACTION_FLIP_SECOND
            else "Available to take",
        )
    )
    card = sj.get_top(state)
    text = Text(f"{label}   ", style="bold", justify="center")
    text.append(
        "—" if card is None else f"[ {card_text(card)} ]",
        style=None if card is None else card_style(card),
    )
    text.append(
        f"\n{instruction if not sj.get_round_over(state) else 'Round complete'}",
        style="dim",
    )
    return text


def deck_summary(state):
    # The engine's unseen pool includes undealt values for hidden board cards.
    unseen = int(sj.get_draw_count(state))
    hidden = int(sj.get_table(state)[..., sj.FINGER_HIDDEN].sum())
    remaining = max(0, unseen - hidden)
    return Text.assemble(
        (f"DRAW PILE   {remaining} cards", "bold"),
        (f"\n{unseen} unseen · {hidden} on boards", "dim"),
        justify="center",
    )


def board(state, seat, name):
    current = sj.get_player(state)
    relative = (seat - current) % state.players
    total = int(sj.get_fixed_perspective_game_scores(state)[seat])
    title = Text(
        f"{'▶ ' if seat == current else ''}{seat + 1}. {name}",
        style="bold cyan" if seat == current else "bold",
    )
    table = Table(
        title=title,
        caption=f"Visible {sj.get_score(state, relative)} · Total {total}",
        expand=True,
        padding=(0, 1),
    )
    for column in range(sj.COLUMN_COUNT):
        table.add_column(str(column + 1), justify="center")
    for row in range(sj.ROW_COUNT):
        cells = []
        for column in range(sj.COLUMN_COUNT):
            card = sj.get_finger(state, row, column, relative)
            cells.append(Text(card_text(card), style=card_style(card)))
        table.add_row(*cells)
    return table


@dataclass
class DecisionDetails:
    summary: Group | Text
    debug: Group | None = None

    def __rich_console__(self, console, options):
        yield self.summary
        if self.debug:
            yield Text("Search debug details", style="bold")
            yield self.debug


def diagnostics(frame, proposal=None):
    decision = proposal or frame.decision
    if decision is None:
        return DecisionDetails(
            Text(
                "No diagnostics at this position.\nStep back to inspect a completed decision."
            )
        )
    sections = decision.diagnostics or (
        policy_section(
            frame.state, decision.probabilities, "Action selection probabilities"
        ),
    )
    output = []
    if proposal:
        output.append(Text("Proposed decision", style="bold cyan"))
    elif not any(section.row_actions for section in sections):
        output.append(
            Text(f"Chosen: {sj.get_action_name(frame.action)}", style="bold cyan")
        )
    sections, debug = _display_sections(sections)
    selected_action = None if proposal else frame.action
    for section in sections:
        output.append(Text(section.title, style="bold"))
        output.extend(_section_contents(section, selected_action))
    debug_contents = []
    for section in debug:
        if section.columns:
            debug_contents.append(Text(section.title, style="bold"))
        debug_contents.extend(_section_contents(section, selected_action))
    return DecisionDetails(
        Group(*output), Group(*debug_contents) if debug_contents else None
    )


def _section_contents(section, selected_action):
    if section.columns:
        yield DiagnosticTable(section, selected_action)
    if section.text:
        yield Text(section.text)
    for key, value in section.metrics.items():
        yield Text(f"{key}: {format_scalar(value)}")


def _select_columns(section, names):
    indices = [section.columns.index(name) for name in names]
    return replace(
        section,
        columns=tuple(names),
        rows=tuple(tuple(row[index] for index in indices) for row in section.rows),
    )


def _action_tables(section):
    """Separate acting statistics from search and training internals."""
    primary = (
        "Action",
        "Selection probability",
        "Visits",
        "Search value",
        "Model prior",
    )
    secondary = {
        "Search prior",
        "Visit share",
        "Training probability",
        "Standard error",
    }
    ordered = [name for name in primary if name in section.columns]
    ordered.extend(
        name
        for name in section.columns
        if name not in primary and name not in secondary
    )
    extra = [name for name in section.columns if name in secondary]
    details = _select_columns(section, ["Action", *extra]) if extra else None
    if details:
        details = replace(details, title="Additional action statistics")
    return _select_columns(section, ordered), details


def _legacy_policy_wins(section):
    seats = range(1, len(section.metrics) + 1)
    if (
        section.columns
        or len(seats) < 2
        or section.metrics.keys() != {f"Seat {seat}" for seat in seats}
        or any(type(value) not in (float, int) for value in section.metrics.values())
    ):
        return None
    return replace(
        section,
        title="Initial model predictions",
        columns=("Seat", "Win probability"),
        rows=tuple((seat, section.metrics[f"Seat {seat}"]) for seat in seats),
        metrics={},
    )


def _display_sections(sections):
    """Present saved model and search data in order, retaining custom sections."""
    models = [
        section for section in sections if section.title == "Initial model predictions"
    ]
    wins, remaining, debug = [], [], []
    for section in sections:
        if section.title == "Initial model predictions":
            continue
        if section.title == "Win estimates (fixed seat order)":
            model = _legacy_policy_wins(section)
            if model:
                models.append(model)
            else:
                remaining.append(section)
            continue
        if section.title == "Win probabilities after search":
            wins.append(section)
            continue
        if section.title == "Search debug details":
            debug.append(section)
            continue
        is_wins = section.title == "Root win estimates" and {"Seat", "Search"} <= set(
            section.columns
        )
        is_actions = section.title in {
            "Search actions",
            "Native search action probabilities",
        } and section.columns[:1] == ("Action",)
        if not (is_wins or is_actions):
            remaining.append(section)
            continue
        # Older recordings kept settings and explanations on the result tables.
        if section.text or section.metrics:
            debug.append(
                DiagnosticSection(
                    section.title, text=section.text, metrics=section.metrics
                )
            )
            section = replace(section, metrics={}, text="")
        if is_wins:
            if "Initial model" in section.columns:
                if not models:
                    saved_model = _select_columns(section, ("Seat", "Initial model"))
                    models.append(
                        replace(
                            saved_model,
                            title="Initial model predictions",
                            columns=("Seat", "Win probability"),
                        )
                    )
                section = _select_columns(
                    section,
                    [name for name in section.columns if name != "Initial model"],
                )
            names = tuple(
                "Win probability" if name == "Search" else name
                for name in section.columns
            )
            wins.append(
                replace(section, title="Win probabilities after search", columns=names)
            )
        else:
            main, statistics = _action_tables(section)
            remaining.append(main)
            if statistics:
                debug.insert(0, statistics)
    return [*models, *wins, *remaining], debug


@dataclass
class DiagnosticTable:
    section: DiagnosticSection
    selected_action: int | None

    def __rich_console__(self, console, options):
        """Flow columns into successive tables, retaining the row label in each."""
        widths = []
        numeric = []
        for index, heading in enumerate(self.section.columns):
            values = [row[index] for row in self.section.rows]
            numeric.append(
                bool(values)
                and all(
                    value in (None, "") or isinstance(value, (int, float))
                    for value in values
                )
            )
            width = max(
                [
                    max(map(cell_len, heading.split()), default=1),
                    *(cell_len(format_scalar(value)) for value in values),
                ]
            )
            if index == 0 and self.section.row_actions:
                width += 2  # Reserve space for the chosen-action marker.
            widths.append(width if numeric[-1] else min(width, 32))

        label_width = widths[0]
        columns = [0]
        if len(widths) > 1:
            widths[0] = min(widths[0], max(1, options.max_width // 2))
        # Adjacent columns share two cells of whitespace.
        used = widths[0]
        for index in range(1, len(widths)):
            if len(columns) > 1 and used + widths[index] + 2 > options.max_width:
                yield self._table(
                    columns, widths, numeric, options.max_width - used, label_width
                )
                columns = [0]
                used = widths[0]
            columns.append(index)
            used += widths[index] + 2
        yield self._table(
            columns, widths, numeric, options.max_width - used, label_width
        )

    def _table(self, columns, widths, numeric, space, label_width):
        table = Table(
            box=box.SIMPLE_HEAD, show_edge=False, padding=(0, 0, 0, 1), pad_edge=False
        )
        for column in columns:
            heading = self.section.columns[column]
            # Keep row labels on one line before spending spare space on headings.
            preferred = max(cell_len(heading), label_width if column == 0 else 0)
            extra = min(max(0, space), max(0, preferred - widths[column]))
            table.add_column(
                Text(heading),
                max_width=widths[column] + extra,
                overflow="fold",
                justify="right" if numeric[column] else "left",
            )
            space -= extra
        for index, row in enumerate(self.section.rows):
            if len(columns) < len(widths) and self.section.row_actions:
                # Per-group metrics are deliberately blank on individual actions.
                # Keep the chosen action as a landmark across every column group.
                action = self.section.row_actions[index]
                if (
                    action is not None
                    and action != self.selected_action
                    and all(row[column] == "" for column in columns[1:])
                ):
                    continue
            cells = [Text(format_scalar(row[column])) for column in columns]
            style = None
            if self.section.row_actions:
                action = self.section.row_actions[index]
                selected = action is not None and action == self.selected_action
                cells[0] = Text("▶ " if selected else "  ") + cells[0]
                style = (
                    "bold cyan reverse"
                    if selected
                    else "bold"
                    if action is None
                    else None
                )
            table.add_row(*cells, style=style)
        return table


def format_scalar(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.9g}"
    return str(value)
