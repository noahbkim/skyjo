"""Public positions and action sets for the checkpoint behavior panel."""

from dataclasses import dataclass

from skyjo.engine import game


@dataclass(frozen=True, slots=True)
class ProbeCase:
    id: str
    family: str
    block: str
    state: game.Skyjo
    tags: dict
    events: dict[str, tuple[int, ...]]
    search: bool = False
