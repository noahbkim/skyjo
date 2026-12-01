"""Source identity shared by the builder and extension loader; no native import."""

import hashlib
from pathlib import Path


def source_digest():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in [root / "native.cpp", *sorted((root / "native").glob("*.hpp"))]:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
