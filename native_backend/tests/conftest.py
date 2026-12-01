import sys
from pathlib import Path

import pytest
import torch

BACKEND = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BACKEND), str(BACKEND.parent / "src")]
sys.path.append(str(BACKEND.parent / "tests"))


def pytest_sessionstart(session):
    torch.set_num_threads(1)


@pytest.fixture(scope="session")
def rich_checkpoint(tmp_path_factory):
    """Exercise rich-board export and spawned loading on a reproducible checkpoint."""
    from skyjo.learning import checkpoint, models

    settings = {
        "name": "equivariant_rich_board_v1",
        "embedding_dimensions": 32,
        "global_state_embedding_dimensions": 64,
        "num_heads": 2,
        "policy_normalization": "groups",
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15)
        model = models.build(settings, players=2, device="cpu")
        return checkpoint.save_checkpoint(
            tmp_path_factory.mktemp("native-checkpoints") / "rich.pth",
            model=model,
            optimizer=None,
            configuration={"model": settings, "players": 2},
        )
