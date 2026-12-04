"""Backend selection for interactive games on machines without a native build."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from native_backend.poc import build
from skyjo.search.player import SearchPlayer
from skyjo.ui.app import DEFAULT_PRESET
from skyjo.ui.config import MatchConfig, SeatConfig, load_preset, prepare_session


def test_unavailable_native_falls_back_only_for_bundled_auto_preset(monkeypatch):
    message = "Install a C++17 compiler to build the native backend."
    monkeypatch.setattr(
        build, "load_for_play", Mock(side_effect=build.NativeBuildUnavailable(message))
    )
    config = load_preset(DEFAULT_PRESET)
    session = prepare_session(config)
    assert isinstance(session.players[1], SearchPlayer)
    opponent = session.recording.players[1]
    assert opponent["backend"] == "python"
    assert message in opponent["backend_note"]

    human, bot = config.seats
    native_config = replace(config, seats=(human, replace(bot, backend="native")))
    with pytest.raises(RuntimeError, match=r"Install a C\+\+17 compiler"):
        prepare_session(native_config)


def test_auto_surfaces_unexpected_native_errors(monkeypatch):
    monkeypatch.setattr(
        build, "load_for_play", Mock(side_effect=RuntimeError("Native ABI mismatch"))
    )
    with pytest.raises(RuntimeError, match="Native ABI mismatch"):
        prepare_session(load_preset(DEFAULT_PRESET))


def test_search_seat_without_backend_keeps_python_and_skips_build(monkeypatch):
    build_attempt = Mock(side_effect=AssertionError("Python seat requested a build"))
    monkeypatch.setattr(build, "load_for_play", build_attempt)
    human, bundled = load_preset(DEFAULT_PRESET).seats
    custom = SeatConfig("Custom", "search", checkpoint=bundled.checkpoint)
    session = prepare_session(MatchConfig((human, custom)))
    assert isinstance(session.players[1], SearchPlayer)
    assert session.recording.players[1]["backend"] == "python"
    build_attempt.assert_not_called()
