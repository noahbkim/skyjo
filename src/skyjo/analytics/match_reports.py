"""Pool completed two-seat face-off reports by checkpoint identity and deal seed."""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from skyjo.analytics.comparisons import summarize_paired_games

_ROLES = ("control", "variant")


def _checksum(data: dict) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _protocol(
    report: dict, wrapper: dict, path: Path
) -> tuple[dict, dict, int | None, bool]:
    """Return comparable settings, display identities, expected pairs and pooling eligibility."""
    endpoints = report.get("endpoints", {})
    identity = report.get("checkpoints", endpoints)
    checkpoints = {role: identity[role] for role in _ROLES if role in identity}
    hashes = {role: actor.get("sha256") for role, actor in checkpoints.items()}
    endpoint = wrapper.get("endpoint", {})
    for role in _ROLES:
        if f"{role}_sha256" in endpoint and endpoint[f"{role}_sha256"] != hashes.get(
            role
        ):
            raise ValueError(
                f"{role} checkpoint differs from the native block endpoint"
            )
    settings = dict(report.get("settings", {}))
    if "first_round" in settings and type(settings["first_round"]) is not bool:
        raise ValueError("first_round must be a boolean")
    count = settings.pop("seed_count", None)
    for field in ("seed", "workers", "threads"):
        settings.pop(field, None)
    for role in _ROLES:
        if role in settings:
            settings[role] = dict(settings[role])
            settings[role].pop("checkpoint", None)
    # A standard report records its full search config. Earlier versions put it
    # in search_by_player. Registered arena blocks instead carry its digest.
    search = report.get("search_by_player", report.get("search"))
    registered = endpoints.get("registration_sha256")
    for digest in (*hashes.values(), registered):
        if digest is not None and not (
            isinstance(digest, str) and re.fullmatch("[0-9a-fA-F]{64}", digest)
        ):
            raise ValueError("invalid checkpoint or registration SHA-256")
    registration = path.parent.parent / "registration.json"
    if registered and path.parent.name == "matches" and registration.is_file():
        plan = json.loads(registration.read_bytes())
        if _checksum(plan) != registered:
            raise ValueError("arena registration checksum differs from the block")
        count = plan["pairs_per_block"]
    explicit = all(
        isinstance(settings.get(role), dict)
        and {"mode", "iterations", "temperature"} <= settings[role].keys()
        and (
            bool(settings[role].get("search")) or settings[role].get("mode") == "policy"
        )
        for role in _ROLES
    )
    legacy_search = isinstance(search, dict) and bool(search)
    if "search_by_player" in report:
        legacy_search = legacy_search and all(search.get(role) for role in _ROLES)
    bound = all(hashes.get(role) for role in _ROLES) and bool(
        explicit or legacy_search or registered
    )
    boundary = report.get("boundary_value_checkpoints", {})
    boundary_hashes = {
        role: value["sha256"] if value is not None else None
        for role, value in boundary.items()
    }
    backend = {game.get("inference_backend") for game in report["games"]}
    if len(backend) != 1:
        raise ValueError("inconsistent inference backends within a match")
    signature = {
        "checkpoints": hashes,
        "settings": settings,
        "search": search,
        "boundary": boundary_hashes,
        "backend": backend.pop(),
        "registration": {k: v for k, v in endpoints.items() if k not in _ROLES},
        "endpoint": endpoint,
        "source": {
            k: v for k, v in report.get("metadata", {}).items() if k.endswith("_sha256")
        },
    }
    return signature, checkpoints, count, bound


def summarize_reports(paths: Sequence[Path], *, seed: int = 0) -> dict:
    """Summarize explicit raw-game JSON files. A deal may belong to only one file."""
    if not paths:
        raise ValueError("Select at least one face-off report")
    match = {}

    def games():
        seen = set()
        first = None
        for path in map(Path, paths):
            try:
                wrapper = json.loads(path.read_bytes())
                if not isinstance(wrapper, dict):
                    raise TypeError("expected a face-off report object")
                report = wrapper.get("result", wrapper)
                rows = report.get("games") if isinstance(report, dict) else None
                if not isinstance(rows, list) or not rows:
                    raise ValueError("expected a nonempty list of raw games")
                checksum = report.pop("block_sha256", None)
                if checksum is not None and _checksum(report) != checksum:
                    raise ValueError("block checksum mismatch")
                protocol, actors, count, bound = _protocol(report, wrapper, path)
                if len(paths) > 1 and not bound:
                    raise ValueError(
                        "pooling requires identified checkpoints and evaluation settings"
                    )
                if first is None:
                    first = protocol
                    match.update(
                        checkpoints=actors,
                        first_round=protocol["settings"].get("first_round"),
                    )
                elif protocol != first:
                    raise ValueError(
                        "checkpoint identities or evaluation settings differ between reports"
                    )
                if count is not None and (
                    type(count) is not int or len(rows) != 2 * count
                ):
                    raise ValueError(
                        "game count does not match the declared number of pairs"
                    )
                seeds = {game["seed"] for game in rows}
                if seen.intersection(seeds):
                    raise ValueError("overlapping deal seeds between reports")
                seen.update(seeds)
                for game in rows:
                    for key in (
                        "checkpoints",
                        "boundary_value_checkpoints",
                        "search_by_player",
                    ):
                        if key in game and game[key] != report.get(key):
                            raise ValueError(f"game {key} differ from the report")
                    yield game
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}: {error}") from error

    summary = summarize_paired_games(games(), seed=seed)
    return {**summary, "reports": len(paths), **match}
