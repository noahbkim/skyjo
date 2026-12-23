"""Load the extension only when it was built from this checkout's sources."""

from .build_info import source_digest

_BUILD_HINT = "Run `python native_backend/build.py` from the repository root."

try:
    from . import _native as native
except ImportError as exc:
    raise ImportError(f"Native backend is not built. {_BUILD_HINT}") from exc

if getattr(native, "source_digest", None) != source_digest():
    raise ImportError(f"Native backend is stale. {_BUILD_HINT}")


def verified_source_digest() -> str:
    """Check both Python contracts before using native search and inference."""
    from .compatibility import require_reference_contract

    require_reference_contract("search")
    require_reference_contract("model")
    return native.source_digest
