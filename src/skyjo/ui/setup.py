"""Matchup editing and recording selection."""

from dataclasses import fields
from pathlib import Path
from typing import ClassVar, get_args, get_type_hints

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Footer,
    Header,
    Input,
    Label,
    Select,
    Static,
)

from skyjo.search.mcts import SearchConfig
from skyjo.simulation import recording

from .config import MatchConfig, SeatConfig, load_preset, prepare_session, save_preset

SEARCH_FIELD_TYPES = get_type_hints(SearchConfig)


class SeatEditor(Vertical):
    def __init__(self, number: int, seat: SeatConfig):
        super().__init__(id=f"seat-{number}")
        self.number = number
        self.seat = seat

    def compose(self) -> ComposeResult:
        with Collapsible(
            title=f"Seat {self.number}: {self.seat.name} ({self.seat.kind})",
            collapsed=True,
        ):
            yield Label("Name")
            yield Input(self.seat.name, classes="name")
            yield Select(
                [(name, name) for name in ("human", "random", "policy", "search")],
                value=self.seat.kind,
                allow_blank=False,
                classes="kind",
            )
            with VerticalScroll(classes="model-options"):
                yield Label("Model checkpoint path")
                yield Input(self.seat.checkpoint or "", classes="checkpoint")
                with Vertical(classes="search-options"):
                    yield Label("Search and inference")
                    yield Select(
                        [
                            ("Prefer native C++", "auto"),
                            ("Python / PyTorch", "python"),
                            ("Native C++ / CPU", "native"),
                        ],
                        value=self.seat.backend,
                        allow_blank=False,
                        classes="backend",
                    )
                    yield Label("Search iterations / action temperature")
                    with Horizontal(classes="input-pair"):
                        yield Input(
                            str(self.seat.iterations),
                            classes="iterations",
                            type="integer",
                        )
                        yield Input(
                            str(self.seat.temperature),
                            classes="temperature",
                            type="number",
                        )
                    with Collapsible(title="Advanced search settings", collapsed=True):
                        for field in fields(SearchConfig):
                            name = field.name
                            value = getattr(self.seat.search, name)
                            label = name.replace("_", " ")
                            if SEARCH_FIELD_TYPES[name] is bool:
                                yield Checkbox(label, value=value, classes=name)
                            else:
                                yield Label(label)
                                yield Input(
                                    "" if value is None else str(value), classes=name
                                )
                        yield Label("Optional boundary checkpoint")
                        yield Input(
                            self.seat.boundary_checkpoint or "",
                            classes="boundary_checkpoint",
                        )

    def on_mount(self):
        self.update_kind()

    @on(Select.Changed, ".kind")
    def update_kind(self):
        kind = self.query_one(".kind", Select).value
        self.query_one(".model-options").display = kind in ("policy", "search")
        self.query_one(".search-options").display = kind == "search"
        self.update_title()

    @on(Input.Changed, ".name")
    def update_title(self):
        name = self.query_one(".name", Input).value
        kind = self.query_one(".kind", Select).value
        self.query_one(Collapsible).title = f"Seat {self.number}: {name} ({kind})"

    def read(self) -> SeatConfig:
        def value(name):
            return self.query_one(f".{name}", Input).value.strip()

        kind = self.query_one(".kind", Select).value
        search = SearchConfig()
        if kind == "search":
            options = {}
            for field in fields(SearchConfig):
                name = field.name
                field_type = SEARCH_FIELD_TYPES[name]
                if field_type is bool:
                    options[name] = self.query_one(f".{name}", Checkbox).value
                    continue
                choices = get_args(field_type)
                if type(None) in choices:
                    field_type = next(
                        choice for choice in choices if choice is not type(None)
                    )
                    options[name] = field_type(value(name)) if value(name) else None
                else:
                    options[name] = field_type(value(name))
            search = SearchConfig(**options)
        return SeatConfig(
            name=value("name"),
            kind=kind,
            checkpoint=value("checkpoint") or None,
            iterations=int(value("iterations")),
            temperature=float(value("temperature")),
            search=search,
            backend=self.query_one(".backend", Select).value
            if kind == "search"
            else "python",
            boundary_checkpoint=value("boundary_checkpoint") or None
            if kind == "search"
            else None,
        )


class SetupScreen(Screen):
    AUTO_FOCUS = "#play"
    BINDINGS: ClassVar = [("q", "app.quit", "Quit")]

    def __init__(self, config=None):
        super().__init__()
        self.config = config or MatchConfig()
        self.busy = False

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="setup-body"):
            yield Static(
                "[bold]Skyjo · Play, watch, replay[/bold]\nConfigure seats below, or open a recorded game."
            )
            with Horizontal(classes="toolbar"):
                yield Input(placeholder="Recording JSON path", id="recording-path")
                yield Button("Open recording", id="open-recording")
            with Horizontal(classes="toolbar"):
                yield Input(placeholder="Matchup TOML path", id="preset-path")
                yield Button("Load preset", id="load-preset")
                yield Button("Save preset", id="save-preset")
            yield Label("Player count / seed")
            with Horizontal(classes="toolbar"):
                yield Select(
                    [(str(i), i) for i in range(2, 9)],
                    value=len(self.config.seats),
                    allow_blank=False,
                    id="seat-count",
                )
                yield Input(
                    "" if self.config.seed is None else str(self.config.seed),
                    placeholder="Random each game",
                    type="integer",
                    valid_empty=True,
                    id="seed",
                )
            with VerticalScroll(id="seat-editors"):
                for i in range(8):
                    seat = (
                        self.config.seats[i]
                        if i < len(self.config.seats)
                        else SeatConfig(f"Player {i + 1}")
                    )
                    yield SeatEditor(i + 1, seat)
        yield Static("", id="setup-status", markup=False)
        with Horizontal(classes="toolbar"):
            yield Button("Play", variant="primary", id="play")
            yield Button("Watch", id="watch")
        yield Footer()

    def on_mount(self):
        self.update_count()

    @on(Select.Changed, "#seat-count")
    def update_count(self):
        count = self.query_one("#seat-count", Select).value
        for i, editor in enumerate(self.query(SeatEditor)):
            editor.display = i < count

    def read(self):
        count = self.query_one("#seat-count", Select).value
        seed = self.query_one("#seed", Input).value.strip()
        return MatchConfig(
            tuple(editor.read() for editor in list(self.query(SeatEditor))[:count]),
            int(seed) if seed else None,
        )

    def status(self, message):
        self.query_one("#setup-status", Static).update(message)

    @on(Button.Pressed)
    def pressed(self, event: Button.Pressed):
        if self.busy:
            return
        action = event.button.id
        try:
            if action == "load-preset":
                config = load_preset(self.path("preset-path"))
                self.app.switch_screen(SetupScreen(config))
            elif action == "save-preset":
                save_preset(self.read(), self.path("preset-path"))
                self.status("Preset saved.")
            elif action == "open-recording":
                self.busy = True
                self.status("Opening recording…")
                self.open_recording(self.path("recording-path"))
            elif action in ("play", "watch"):
                config = self.read()
                humans = sum(seat.kind == "human" for seat in config.seats)
                if action == "watch" and humans:
                    raise ValueError("Watch needs automated players in every seat")
                if action == "play" and not humans:
                    raise ValueError(
                        "Play needs at least one human seat; use Watch for automated games"
                    )
                self.busy = True
                self.status(
                    "Preparing native AI (first game may compile C++)…"
                    if any(seat.backend != "python" for seat in config.seats)
                    else "Preparing players…"
                )
                self.start_game(config, action)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            self.busy = False
            self.status(str(error))

    def path(self, widget_id):
        text = self.query_one(f"#{widget_id}", Input).value.strip()
        if not text:
            raise ValueError("Enter a file path first")
        return Path(text).expanduser()

    @work(thread=True, exit_on_error=False)
    def start_game(self, config, mode):
        try:
            session = prepare_session(config)
            self.app.call_from_thread(self.open_table, session.recording, session, mode)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            ImportError,
        ) as error:
            self.app.call_from_thread(self.failed, str(error))

    @work(thread=True, exit_on_error=False)
    def open_recording(self, path):
        try:
            saved = recording.load(path)
            self.app.call_from_thread(self.open_table, saved, None, "replay")
        except (OSError, ValueError) as error:
            self.app.call_from_thread(self.failed, str(error))

    def failed(self, message):
        self.busy = False
        if self.is_mounted:
            self.status(message)

    def open_table(self, saved, session, mode):
        from .table import TableScreen

        self.busy = False
        if self.is_mounted:
            self.app.push_screen(TableScreen(saved, session=session, mode=mode))
            if session is not None:
                for seat in saved.players:
                    if note := seat.get("backend_note"):
                        self.app.notify(note, title=seat["name"])
