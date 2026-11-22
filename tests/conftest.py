import os
import sys
from pathlib import Path

import torch


def pytest_sessionstart(session):
    # This suite also runs beside long-lived local training jobs.
    torch.set_num_threads(1)


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), os.environ.get("SKYJO_SOURCE", str(ROOT / "reference/src"))]
