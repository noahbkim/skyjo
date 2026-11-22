"""Load the extension only when it was built from this checkout's sources."""

from .build_info import source_digest

try:
    from . import _native as native
except ImportError as exc:
    raise ImportError(
        "Native backend is not built; run `python build.py` in this checkout"
    ) from exc

if getattr(native, "source_digest", None) != source_digest():
    raise ImportError("Native backend is stale; run `python build.py` in this checkout")
