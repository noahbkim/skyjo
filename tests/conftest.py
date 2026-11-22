import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), os.environ.get("SKYJO_SOURCE", str(ROOT / "reference/src"))]
