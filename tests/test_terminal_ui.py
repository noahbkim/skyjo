"""A few end-to-end checks of terminal input, playback, and worker lifetimes."""

import asyncio
import threading
from dataclasses import replace

import pytest
from rich.console import Console
from textual.widgets import Button, Collapsible, Input, Static

from skyjo.engine import game as sj
from skyjo.search.configuration import preset
from skyjo.simulation import recording
from skyjo.simulation.decisions import DiagnosticSection, PlayerDecision
from skyjo.simulation.player import RandomPlayer
from skyjo.simulation.session import GameSession
from skyjo.ui import render
from skyjo.ui.app import SkyjoApp
from skyjo.ui.config import MatchConfig, SeatConfig, save_preset
from skyjo.ui.setup import SetupScreen
from skyjo.ui.table import TableScreen


def test_default_game_plays_against_bundled_cp13(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("secrets.randbits", lambda bits: 2718)

    async def scenario():
        app = SkyjoApp()
        async with app.run_test(size=(100, 40)) as pilot:
            assert app.screen.query_one("#seed", Input).value == ""
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            table = app.screen
            assert isinstance(table, TableScreen), table.query_one(
                "#setup-status"
            ).renderable
            assert table.saved.seed == 2718
            human, opponent = table.saved.players
            assert (human["kind"], opponent["kind"]) == ("human", "search")
            assert opponent["checkpoint_sha256"] == (
                "63b3a40c19aca9d3c6f0eb017e4415d1b2adec58b034ae33157de9367aa23443"
            )
            assert opponent["search"]["dirichlet_epsilon"] == 0

            table.query_one("#action-0", Button).press()
            await pilot.pause()
            await app.workers.wait_for_complete()
            reply = table.saved.frames[1]
            assert sj.get_player(reply.state) == 1
            assert reply.action is not None and sj.actions(reply.state)[reply.action]
            metrics = next(
                section.metrics
                for section in reply.decision.diagnostics
                if section.title == "Search debug details"
            )
            assert metrics["Iterations"] == 512
            assert metrics["Temperature"] == 0
            if opponent["backend"] == "native":
                assert metrics["Tree nodes"] > 0
            foldout = table.query_one("#search-debug", Collapsible)
            assert foldout.display and foldout.collapsed
            foldout.collapsed = False
            await pilot.pause()
            assert table.query_one("#debug-content").region.height > 0

    asyncio.run(scenario())


def test_setup_preserves_and_edits_strategy_configuration(tmp_path):
    async def scenario():
        search = preset("gumbel", gumbel_scale=0.0, dirichlet_alpha=0.4)
        config = MatchConfig(
            (
                SeatConfig("Human", "human"),
                SeatConfig(
                    "Search", "search", str(tmp_path / "model.pth"), search=search
                ),
            )
        )
        app = SkyjoApp()
        async with app.run_test(size=(100, 40)) as pilot:
            app.push_screen(SetupScreen(config))
            await pilot.pause()
            assert app.screen.read() == config
            app.screen.query_one("#seed", Input).value = "0"
            assert app.screen.read().seed == 0
            app.screen.query_one("#seat-2 .gumbel_scale", Input).value = "0.5"
            app.screen.query_one("#seat-2 .dirichlet_alpha", Input).value = ""
            updated = app.screen.read().seats[1].search
            assert updated.gumbel_scale == 0.5
            assert updated.dirichlet_alpha is None
            assert updated.root_strategy == "gumbel"
            assert updated.target_strategy == "completed_q"

    asyncio.run(scenario())


def test_setup_human_action_and_replay_navigation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    preset_path = tmp_path / "random.toml"
    save_preset(MatchConfig(seed=0), preset_path)

    async def scenario():
        app = SkyjoApp(preset=preset_path)
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            assert isinstance(app.screen, SetupScreen)
            assert app.screen.query_one("#setup-body").scroll_y == 0
            app.screen.query_one("#play", Button).press()
            await pilot.pause()
            screen = app.screen
            assert isinstance(screen, TableScreen)
            screen.playing = False
            assert screen.query_one("#action-0").display
            assert not screen.query_one("#action-2").display
            screen.query_one("#action-1").scroll_visible(immediate=True)
            await pilot.pause()
            assert screen.query_one("#boards-pane").scroll_y > 0
            screen.query_one("#action-1", Button).press()
            await pilot.pause()
            assert len(screen.saved.frames) == 2
            assert screen.saved.frames[0].action == sj.MASK_FLIP_SECOND_RIGHT
            assert (
                recording.load(screen.output_path).frames[0].action
                == sj.MASK_FLIP_SECOND_RIGHT
            )
            await pilot.press("left")
            assert screen.cursor == 0
            assert not screen.playing
            assert not screen.query_one("#human-controls").display
            await pilot.press("right")
            assert screen.cursor == 1
            screen.query_one("#save-path", Input).value = str(tmp_path / "copy.json")
            screen.query_one("#save-as", Button).press()
            await pilot.pause()
            copy = recording.load(tmp_path / "copy.json")
            screen.action_setup()
            await pilot.pause()
            app.push_screen(TableScreen(copy))
            await pilot.pause()
            assert not app.screen.playing
            await pilot.press("right", "left")
            assert app.screen.cursor == 0

    asyncio.run(scenario())


def test_live_undo_replaces_the_autosaved_line_after_a_bot_reply(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    preset = tmp_path / "random.toml"
    save_preset(MatchConfig(seed=0), preset)

    async def scenario():
        app = SkyjoApp(preset=preset)
        async with app.run_test(size=(100, 40)) as pilot:
            assert await pilot.click("#play")
            await app.workers.wait_for_complete()
            await pilot.pause()
            screen = app.screen
            screen.playing = False
            opening = recording.to_dict(screen.saved)
            screen.human_action(sj.MASK_FLIP_SECOND_RIGHT)
            screen.action_next()
            await app.workers.wait_for_complete()
            screen.action_next()
            assert len(screen.saved.frames) == 3

            await pilot.press("left", "u")
            assert screen.cursor == 1
            assert len(screen.saved.frames) == 3
            await pilot.press("l")
            assert await pilot.click("#undo")
            assert screen.at_live and screen.query_one("#human-controls").display
            assert recording.to_dict(recording.load(screen.output_path)) == opening
            screen.human_action(sj.MASK_FLIP_SECOND_BELOW)
            saved = recording.load(screen.output_path)
            assert len(saved.frames) == 2
            assert saved.frames[0].action == sj.MASK_FLIP_SECOND_BELOW

    asyncio.run(scenario())


def test_undo_during_search_discards_the_pending_reply(tmp_path):
    finish = threading.Event()

    class SlowPlayer(RandomPlayer):
        def get_decision(self, state, *, diagnostics=True):
            finish.wait(10)
            return super().get_decision(state, diagnostics=diagnostics)

    async def scenario():
        session = GameSession(
            [None, SlowPlayer()], seed=0, metadata=[{"name": "You"}, {"name": "Bot"}]
        )
        app = SkyjoApp()
        async with app.run_test() as pilot:
            screen = TableScreen(
                session.recording,
                session=session,
                mode="play",
                output_path=tmp_path / "pending.json",
            )
            app.push_screen(screen)
            await pilot.pause()
            screen.human_action(sj.MASK_FLIP_SECOND_RIGHT)
            screen.action_next()
            assert screen.busy
            try:
                await pilot.press("u")
                screen.action_next()
            finally:
                finish.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert screen.playing and screen.at_live and session.human_turn
            assert screen.proposal is None
            assert len(recording.load(screen.output_path).frames) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("pause_search", [False, True])
def test_live_reply_while_reviewing_history(tmp_path, pause_search):
    ready = threading.Event()

    class SlowOpponent(RandomPlayer):
        def get_decision(self, state, *, diagnostics=True):
            ready.wait(5)
            return super().get_decision(state, diagnostics=diagnostics)

    async def scenario():
        session = GameSession(
            [None, SlowOpponent()], seed=0, metadata=[{"name": "You"}, {"name": "AI"}]
        )
        app = SkyjoApp()
        async with app.run_test() as pilot:
            table = TableScreen(
                session.recording,
                session=session,
                mode="play",
                output_path=tmp_path / "game.json",
            )
            app.push_screen(table)
            await pilot.pause()
            table.action_human_draw()  # A mistyped shortcut cannot pause the game.
            assert table.playing
            table.human_action(sj.MASK_FLIP_SECOND_BELOW)
            assert table.busy
            await pilot.press("left")
            assert table.cursor == 0 and table.playing
            if pause_search:
                await pilot.press("space")
            ready.set()
            await app.workers.wait_for_complete()
            if pause_search:
                assert len(table.saved.frames) == 2 and table.proposal is not None
                await pilot.press("space")
            assert table.cursor == 0 and table.playing
            assert session.human_turn
            assert len(recording.load(table.output_path).frames) == 3
            assert not table.query_one("#human-controls").display
            await pilot.press("right", "l")
            assert table.at_live and table.query_one("#human-controls").display
            assert table.playing

    try:
        asyncio.run(scenario())
    finally:
        ready.set()


def test_pause_buffers_one_decision_and_late_results_cannot_advance_new_screen(
    tmp_path,
):
    ready = threading.Event()

    class SlowPlayer(RandomPlayer):
        calls = 0

        def get_decision(self, state, *, diagnostics=True):
            self.calls += 1
            ready.wait(5)
            return super().get_decision(state, diagnostics=diagnostics)

    async def scenario():
        player = SlowPlayer()
        session = GameSession(
            [player, player], seed=0, metadata=[{"name": "A"}, {"name": "B"}]
        )
        app = SkyjoApp()
        async with app.run_test(size=(80, 24)) as pilot:
            screen = TableScreen(
                session.recording,
                session=session,
                mode="watch",
                output_path=tmp_path / "watch.json",
            )
            app.push_screen(screen)
            await pilot.pause()
            screen.timer.pause()
            screen.action_toggle_play()
            screen.action_next()
            screen.action_next()
            assert screen.busy
            ready.set()
            await pilot.pause()
            assert player.calls == 1
            assert len(screen.saved.frames) == 1
            assert screen.proposal is not None
            screen.action_next()
            assert len(screen.saved.frames) == 2
            ready.clear()
            screen.action_toggle_play()
            await pilot.press("left")
            assert screen.cursor == 0 and screen.playing
            ready.set()
            await app.workers.wait_for_complete()
            ready.clear()
            screen.tick()
            assert len(screen.saved.frames) == 3 and screen.cursor == 0
            assert screen.playing
            screen.action_setup()
            await pilot.pause()
            ready.set()
            await pilot.pause()
            assert isinstance(app.screen, SetupScreen)
            assert len(session.recording.frames) == 3

    try:
        asyncio.run(scenario())
    finally:
        ready.set()


@pytest.mark.parametrize("players", [2, 8])
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
def test_boards_stack_above_full_width_diagnostics_and_scroll(tmp_path, players, size):
    async def scenario():
        session = GameSession(
            [RandomPlayer()] * players,
            seed=0,
            metadata=[{"name": f"P{i}"} for i in range(players)],
        )
        app = SkyjoApp()
        async with app.run_test(size=size) as pilot:
            app.push_screen(
                TableScreen(
                    session.recording,
                    session=session,
                    mode="watch",
                    output_path=tmp_path / "eight.json",
                )
            )
            await pilot.pause()
            screen = app.screen
            assert len(screen.query(".board")) == players
            pane = screen.query_one("#boards-pane")
            details = screen.query_one("#diagnostics-pane")
            content = screen.query_one("#table-content")
            assert pane.region.height > 0
            assert pane.region.bottom == details.region.y
            assert pane.region.width == details.region.width == content.region.width
            assert pane.region.height <= content.region.height / 2
            assert details.region.height > 0
            if players == 2 and size[1] == 40:
                assert pane.region.height == 10
                assert pane.max_scroll_y == 0
            else:
                assert pane.max_scroll_y > 0
                pane.scroll_to(y=pane.max_scroll_y, animate=False)
                await pilot.pause()
                assert pane.scroll_y > 0

    asyncio.run(scenario())


def test_player_failure_pauses_without_losing_the_current_position(tmp_path):
    class FailingPlayer:
        def get_action_probabilities(self, state):
            raise RuntimeError("Checkpoint evaluator failed")

    async def scenario():
        session = GameSession(
            [FailingPlayer(), RandomPlayer()],
            seed=0,
            metadata=[{"name": "Broken"}, {"name": "Bot"}],
        )
        app = SkyjoApp()
        async with app.run_test() as pilot:
            screen = TableScreen(
                session.recording,
                session=session,
                mode="watch",
                output_path=tmp_path / "failed.json",
            )
            app.push_screen(screen)
            await pilot.pause()
            await app.workers.wait_for_complete()
            assert not screen.playing
            assert not screen.busy
            assert "Checkpoint evaluator failed" in screen.message
            assert len(screen.saved.frames) == 1
            assert not recording.load(screen.output_path).complete

    asyncio.run(scenario())


def test_autosave_io_error_allows_ai_reply_and_save_as(tmp_path):
    async def scenario():
        session = GameSession(
            [None, RandomPlayer()], seed=0, metadata=[{"name": "You"}, {"name": "AI"}]
        )
        async with SkyjoApp().run_test() as pilot:
            # A directory cannot be replaced by the autosave file.
            table = TableScreen(
                session.recording, session=session, mode="play", output_path=tmp_path
            )
            pilot.app.push_screen(table)
            await pilot.pause()
            table.human_action(sj.MASK_FLIP_SECOND_BELOW)
            await pilot.app.workers.wait_for_complete()
            assert table.playing and session.human_turn
            assert len(table.saved.frames) == 3
            assert "Save As" in table.query_one("#table-message").renderable
            copy = tmp_path / "copy.json"
            table.query_one("#save-path", Input).value = str(copy)
            table.query_one("#save-as", Button).press()
            await pilot.pause()
            assert len(recording.load(copy).frames) == 3
            table.action_toggle_play()
            table.human_action(sj.MASK_DRAW)
            assert not table.playing and len(table.saved.frames) == 4

    asyncio.run(scenario())


def test_card_context_distinguishes_draw_from_reveal_and_take():
    session = GameSession([None, None], seed=0, metadata=[{"name": "A"}, {"name": "B"}])
    assert "125 cards" in render.deck_summary(session.state).plain
    for _ in range(2):
        session.advance(action=sj.MASK_FLIP_SECOND_BELOW)
    assert "125 cards" in render.deck_summary(session.state).plain
    assert render.current_card(session.state).plain.startswith("DISCARD")
    session.advance(action=sj.MASK_DRAW)
    assert "124 cards" in render.deck_summary(session.state).plain
    assert render.current_card(session.state).plain.startswith("DRAWN CARD")
    session.advance(action=sj.MASK_REPLACE)
    session.advance(action=sj.MASK_TAKE)
    assert "124 cards" in render.deck_summary(session.state).plain
    assert render.current_card(session.state).plain.startswith("TAKEN FROM DISCARD")


def test_diagnostics_reflow_on_resize_without_losing_columns_or_precision(tmp_path):
    async def scenario():
        session = GameSession(
            [RandomPlayer()] * 2, seed=0, metadata=[{"name": "A"}, {"name": "B"}]
        )
        note = "The probability and estimated value are shown for every legal action."
        proposal = PlayerDecision(
            RandomPlayer().get_action_probabilities(session.state),
            (
                DiagnosticSection(
                    "Precise values",
                    text=note,
                    columns=("Action", *(f"Value {i}" for i in range(8))),
                    rows=(("Below",) + (0.99999994, 0.0000000123456789) * 4,),
                ),
            ),
        )
        app = SkyjoApp()
        async with app.run_test(size=(160, 40)) as pilot:
            screen = TableScreen(
                session.recording,
                session=session,
                mode="watch",
                output_path=tmp_path / "precision.json",
            )
            app.push_screen(screen)
            await pilot.pause()
            screen.action_toggle_play()
            screen.proposal = proposal
            screen.refresh_table()
            await pilot.pause()
            pane = screen.query_one("#diagnostics-pane")
            widget = screen.query_one("#diagnostics", Static)
            for width in (160, 80, 42, 160):
                await pilot.resize_terminal(width, 24)
                await pilot.pause()
                assert widget.size.width <= width
                assert pane.max_scroll_x == 0
                rendered = "\n".join(
                    widget.render_line(i).text for i in range(widget.size.height)
                )
                assert rendered.count("Below") == rendered.count("Action")
                assert (rendered.count("Below") > 1) == (width < 160)
                for index in range(8):
                    assert f"Value {index}" in rendered
                assert rendered.count("1.23456789e-08") == 4
                assert rendered.count("0.99999994") == 4
                assert "".join(note.split()) in "".join(rendered.split())

    asyncio.run(scenario())


def test_action_highlighting_uses_exact_row_and_waits_for_commit():
    session = GameSession([None, None], seed=0, metadata=[{"name": "A"}, {"name": "B"}])
    probabilities = RandomPlayer().get_action_probabilities(session.state)
    section = DiagnosticSection(
        "Actions",
        columns=("Action", "Probability", "Value"),
        rows=(("Group", 1.0, None), ("  Below", 0.5, ""), ("  Right", 0.5, "")),
        row_actions=(None, sj.MASK_FLIP_SECOND_BELOW, sj.MASK_FLIP_SECOND_RIGHT),
    )
    decision = PlayerDecision(probabilities, (section,))
    frame = replace(
        session.recording.frames[0], action=sj.MASK_FLIP_SECOND_RIGHT, decision=decision
    )
    console = Console(width=100)
    segments = list(console.render(render.diagnostics(frame)))
    text = "".join(segment.text for segment in segments)
    assert text.count("▶") == 1
    assert "▶   Right" in text
    assert "Chosen:" not in text
    assert "—" in text
    assert any(
        "Right" in segment.text and segment.style.reverse for segment in segments
    )

    pending = "".join(
        segment.text for segment in console.render(render.diagnostics(frame, decision))
    )
    assert "Proposed decision" in pending
    assert "▶" not in pending

    legacy = replace(
        frame,
        decision=replace(decision, diagnostics=(replace(section, row_actions=()),)),
    )
    legacy_text = "".join(
        segment.text for segment in console.render(render.diagnostics(legacy))
    )
    assert "Chosen:" in legacy_text
    assert "▶" not in legacy_text

    fallback = replace(frame, decision=replace(decision, diagnostics=()))
    fallback_text = "".join(
        segment.text for segment in console.render(render.diagnostics(fallback))
    )
    assert fallback_text.count("▶") == 1


@pytest.mark.parametrize("source", ["combined", "separate", "search_only"])
def test_saved_search_results_reuse_only_recorded_model_values(source):
    if source == "search_only":
        wins = DiagnosticSection(
            "Root win estimates",
            columns=("Seat", "Search"),
            rows=((1, 0.4),),
            metrics={"Iterations": 512},
        )
        actions = DiagnosticSection(
            "Native search action probabilities",
            columns=("Action", "Probability"),
            rows=(("Below", 1.0),),
            row_actions=(0,),
        )
    else:
        wins = DiagnosticSection(
            "Root win estimates",
            columns=("Seat", "Initial model", "Search"),
            rows=((1, 0.3, 0.4),),
        )
        actions = DiagnosticSection(
            "Search actions",
            columns=(
                "Action",
                "Visits",
                "Model prior",
                "Search prior",
                "Visit share",
                "Training probability",
                "Standard error",
                "Custom metric",
            ),
            rows=(("Below", 42, 0.4, 0.345678912, 1.0, 1.0, 0.0, 8),),
            row_actions=(0,),
            metrics={"Iterations": 512},
        )
    sections = [actions, wins]
    if source == "separate":
        sections.append(
            DiagnosticSection(
                "Initial model predictions",
                columns=("Seat", "Win probability", "Raw points"),
                rows=((1, 0.3, 12),),
            )
        )
    session = GameSession([None, None], seed=0, metadata=[{"name": "A"}, {"name": "B"}])
    frame = session.recording.frames[0]
    decision = PlayerDecision(
        RandomPlayer().get_action_probabilities(frame.state), tuple(sections)
    )
    details = render.diagnostics(replace(frame, decision=decision, action=0))
    console = Console(width=120)
    visible = "".join(segment.text for segment in console.render(details.summary))
    debugging = "".join(segment.text for segment in console.render(details.debug))
    assert visible.index("Win probabilities after search") < visible.index(
        actions.title
    )
    assert "Iterations" not in visible and "Iterations: 512" in debugging
    assert "▶ Below" in visible
    if source == "search_only":
        assert "Initial model" not in visible
    else:
        assert visible.index("Initial model predictions") < visible.index(
            "Win probabilities after search"
        )
        assert visible.count("0.3") == 1
        assert "Model prior" in visible and "Custom metric" in visible
        for name in (
            "Search prior",
            "Visit share",
            "Training probability",
            "Standard error",
        ):
            assert name not in visible and name in debugging
        assert "▶ Below" in debugging and "0.345678912" in debugging
    assert ("Raw points" in visible) == (source == "separate")


def test_legacy_policy_forecast_precedes_policy_without_reordering_custom_sections():
    session = GameSession([None, None], seed=0, metadata=[{"name": "A"}, {"name": "B"}])
    frame = session.recording.frames[0]
    policy = DiagnosticSection("Model policy (greedy selection)")
    legacy = DiagnosticSection(
        "Win estimates (fixed seat order)", metrics={"Seat 1": 0.7, "Seat 2": 0.3}
    )
    for forecast in (legacy, replace(legacy, metrics={"Confidence": 0.7})):
        proposal = PlayerDecision(
            RandomPlayer().get_action_probabilities(frame.state), (policy, forecast)
        )
        details = render.diagnostics(frame, proposal)
        text = "".join(
            segment.text for segment in Console(width=80).render(details.summary)
        )
        if forecast is legacy:
            assert text.index("Initial model predictions") < text.index(policy.title)
            assert "0.7" in text and "0.3" in text
        else:
            assert text.index(policy.title) < text.index(forecast.title)
            assert "Confidence: 0.7" in text
