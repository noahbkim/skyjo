"""Fail closed when the reference semantics implemented in C++ have changed.

Model experiments can select PyTorch inference independently of native search.
Review a changed Python rule or model against the differential tests before
updating its digest.
"""

import hashlib
import importlib
import json
from functools import cache
from pathlib import Path


@cache
def require_reference_contract(component: str):
    manifest = json.loads(
        Path(__file__).with_name("reference_contract.json").read_text()
    )
    for name, expected in manifest[component].items():
        module = importlib.import_module(name)
        actual = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"Native {component} contract has not been reviewed for {name}. "
                "Use PyTorch inference for model changes, or reference search for "
                "rule/search changes. Review parity before updating the contract."
            )
