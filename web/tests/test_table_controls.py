"""Exercise the visible board and its move requests without a game server.

Install Playwright and Chromium, or set SKYJO_BROWSER_CHANNEL=chrome to use
an installed Chrome. Every browser request is handled by the test.
"""

import os
from pathlib import Path
from urllib.parse import urlsplit

import pytest

playwright = pytest.importorskip("playwright.sync_api")
STATIC = Path(__file__).resolve().parents[1] / "skyjo_web" / "static"


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as pw:
        channel = os.getenv("SKYJO_BROWSER_CHANNEL")
        if not channel and not Path(pw.chromium.executable_path).exists():
            pytest.skip(
                "Install Playwright Chromium or select an installed Chrome channel"
            )
        with pw.chromium.launch(channel=channel) as chromium:
            yield chromium


@pytest.mark.parametrize(
    ("phase", "legal", "keep", "targets", "action"),
    [
        ("drawn", [5, 16, 17], False, [1], 5),
        ("drawn", [5, 16, 17], True, [0, 1], 17),
        ("drawn", [16, 17], False, [0, 1], 17),
        ("taken", [16, 17], False, [0, 1], 17),
    ],
)
def test_highlighted_slot_submits_the_selected_action(
    browser, phase, legal, keep, targets, action
):
    # Hidden slot 1 can be flipped (5) or replaced (17). Other hidden slots
    # still have to be excluded when the server withholds their actions.
    row = [11, "hidden", "cleared", "hidden"]
    game = {
        "id": "table",
        "revision": 8,
        "phase": phase,
        "status": "active",
        "round": 1,
        "scores": [0, 0],
        "held_card": 3,
        "discard_card": 7,
        "draw_count": 99,
        "boards": [[row] * 3, [row] * 3],
        "legal_actions": legal,
    }
    moves = []

    def serve(route):
        path = urlsplit(route.request.url).path
        if path == "/api/me":
            return route.fulfill(json={"player": {"name": "Tester"}})
        if path == "/api/game":
            return route.fulfill(json={"game": game})
        if path == "/api/game/table/move":
            # Leave the request pending so the UI can be checked during a turn.
            moves.append(route)
        elif path in ("/", "/static/app.css", "/static/app.js"):
            name = "index.html" if path == "/" else Path(path).name
            return route.fulfill(path=STATIC / name)
        else:
            return route.abort()

    with browser.new_page() as page:
        page.route("**/*", serve)
        page.goto("http://skyjo.test/")
        slots = page.locator(".human .board-grid > *")
        slots.first.wait_for()
        if keep:
            page.get_by_role("button", name="Keep", exact=False).click()
        page.mouse.move(0, 0)
        outlined = """cards => cards.flatMap((card, i) =>
            getComputedStyle(card).outlineStyle === 'solid' ? [i] : [])"""
        assert slots.evaluate_all(outlined) == targets
        assert (
            slots.evaluate_all(
                "cards => cards.flatMap((c,i) => c.matches('button:enabled') ? [i] : [])"
            )
            == targets
        )
        assert not moves
        with page.expect_request("**/api/game/table/move"):
            slots.nth(1).click()
        assert [r.request.post_data_json for r in moves] == [
            {"action": action, "revision": 8}
        ]
        assert slots.count() == 12
        assert slots.evaluate_all(outlined) == []
        moves[0].fulfill(status=503, json={"error": "Game worker busy"})
