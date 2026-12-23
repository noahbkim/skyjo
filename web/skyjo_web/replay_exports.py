"""Read the owner's game exports and maintain the eligible local replay list."""

import gzip
import json
import re
from http.cookiejar import CookieJar
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import (
    HTTPCookieProcessor,
    HTTPRedirectHandler,
    Request,
    build_opener,
)

_MANIFEST = ".eligible-replays.json"
_GAME_FILE = re.compile(r"[A-Za-z0-9_-]+\.json")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _origin(value: str) -> str:
    url = urlsplit(value)
    if (
        not url.hostname
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or not (
            url.scheme == "https"
            or url.scheme == "http"
            and url.hostname in ("localhost", "127.0.0.1", "::1")
        )
    ):
        raise ValueError("Supply an HTTPS site origin or a local HTTP origin.")
    return f"{url.scheme}://{url.netloc}"


def _write_json(path: Path, value) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", delete_on_close=False) as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.close()
        Path(stream.name).replace(path)


def replay_paths(destination: Path) -> list[Path]:
    """Return the latest sync selection, or the files in a plain export directory."""
    if not destination.is_dir():
        raise FileNotFoundError(destination)
    manifest = destination / _MANIFEST
    if not manifest.exists():
        return sorted(
            path for path in destination.glob("*.json") if not path.name.startswith(".")
        )
    names = json.loads(manifest.read_bytes())
    if (
        not isinstance(names, list)
        or not all(
            isinstance(name, str) and _GAME_FILE.fullmatch(name) for name in names
        )
        or len(names) != len(set(names))
    ):
        raise ValueError(f"Invalid replay selection in {manifest}")
    return [destination / name for name in names]


def _current(path: Path, game: dict) -> bool:
    try:
        doc = json.loads(path.read_bytes())
        web = doc["web"]
        return (
            doc["format"] == "skyjo.game-recording"
            and bool(doc["frames"])
            and doc["players"][web["human_seat"]]["name"] == game["name"]
            and doc["match_metadata"] == game["match_metadata"]
            and all(
                web[key] == game[key]
                for key in (
                    "id",
                    "human_seat",
                    "opponent_id",
                    "hidden",
                    "status",
                    "result",
                    "updated_at",
                    "undos_used",
                )
            )
        )
    except (FileNotFoundError, ValueError, TypeError, IndexError, KeyError):
        return False


def sync_replays(destination: Path, origin: str, owner_secret: str) -> list[Path]:
    """Fetch changed eligible replays; atomically publish selection after success."""
    origin = _origin(origin)
    session = build_opener(HTTPCookieProcessor(CookieJar()), _NoRedirect())

    def fetch(path, body=None):
        request = Request(
            origin + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Origin": origin,
                "Content-Type": "application/json",
                "Accept-Encoding": "gzip",
            },
        )
        with session.open(request, timeout=30) as response:
            data = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                data = gzip.decompress(data)
            return json.loads(data)

    if fetch("/api/admin/login", {"secret": owner_secret}).get("admin") is not True:
        raise PermissionError("Owner login failed.")
    games = fetch("/api/admin/games")["games"]
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = destination / _MANIFEST
    if not manifest.exists():
        # An interrupted first sync must not expose its partial downloads to offline readers.
        _write_json(manifest, [])
    paths = []
    for game in games:
        if game["hidden"] or game["name"].casefold() == "codex":
            continue
        name = f"{game['id']}.json"
        if not _GAME_FILE.fullmatch(name):
            raise ValueError("Invalid site game ID.")
        path = destination / name
        if not _current(path, game):
            doc = fetch(f"/api/admin/games/{game['id']}/replay")
            web = doc["web"]
            if (
                web["id"] != game["id"]
                or doc["players"][web["human_seat"]]["name"] != game["name"]
            ):
                raise ValueError(f"Unexpected replay identity for {name}")
            if web["hidden"]:
                continue  # Moderated after the game list was fetched.
            _write_json(path, doc)
        paths.append(path)
    _write_json(manifest, [path.name for path in paths])
    return paths
