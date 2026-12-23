import io
import json

import pytest
from skyjo_web import replay_exports
from skyjo_web.replay_exports import replay_paths, sync_replays


def test_sync_tracks_undo_and_moderation_without_refetching_unchanged_games(
    tmp_path, monkeypatch
):
    def game(key, name="Uro"):
        return {
            "id": key,
            "name": name,
            "human_seat": 0,
            "hidden": False,
            "opponent_id": "CP13",
            "status": "active",
            "result": None,
            "updated_at": "first",
            "undos_used": 0,
            "match_metadata": {},
        }

    games = [game("live"), game("stable"), game("removed"), game("test", "Codex")]
    fetched = []
    unavailable = {"stable"}

    class OwnerAPI:
        def open(self, request, timeout):
            assert request.get_header("Origin") == "https://skyjo.test"
            path = request.selector
            if path == "/api/admin/login":
                assert json.loads(request.data) == {"secret": "fixture"}
                doc = {"admin": True}
            elif path == "/api/admin/games":
                doc = {"games": games}
            else:
                key = path.split("/")[4]
                if key in unavailable:
                    raise OSError("Offline")
                row = next(row for row in games if row["id"] == key)
                fetched.append(key)
                web = {
                    k: v for k, v in row.items() if k not in ("name", "match_metadata")
                }
                if key == "just-hidden":
                    web["hidden"] = True
                doc = {
                    "format": "skyjo.game-recording",
                    "match_metadata": {},
                    "web": web,
                    "players": [{"name": row["name"]}],
                    "frames": [f"revision {row['undos_used']}"],
                }
            response = io.BytesIO(json.dumps(doc).encode())
            response.headers = {}
            return response

    monkeypatch.setattr(replay_exports, "build_opener", lambda *_: OwnerAPI())
    with pytest.raises(OSError):
        sync_replays(tmp_path, "https://skyjo.test", "fixture")
    assert fetched == ["live"]
    assert replay_paths(tmp_path) == []
    unavailable.clear()
    paths = sync_replays(tmp_path, "https://skyjo.test", "fixture")
    assert [p.stem for p in paths] == fetched == ["live", "stable", "removed"]

    games[0]["undos_used"] = 1
    games[2]["hidden"] = True
    games.append(game("just-hidden"))
    fetched.clear()
    paths = sync_replays(tmp_path, "https://skyjo.test", "fixture")
    assert fetched == ["live", "just-hidden"]
    assert (
        replay_paths(tmp_path)
        == paths
        == [tmp_path / "live.json", tmp_path / "stable.json"]
    )
    assert json.loads(paths[0].read_bytes())["frames"] == ["revision 1"]


def test_replay_inputs_stay_inside_the_selected_directory(tmp_path):
    (tmp_path / ".eligible-replays.json").write_text('["../replay.json"]')
    with pytest.raises(ValueError):
        replay_paths(tmp_path)


def test_sync_requires_secure_transport_for_remote_owner_login(tmp_path):
    with pytest.raises(ValueError):
        sync_replays(tmp_path, "http://skyjo.test", "fixture")
