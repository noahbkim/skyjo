"""Load the released CP13 CPU opponent and give each game its own search stream."""

import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import Lock

import numpy as np

from skyjo.search.configuration import SearchConfig

CHECKPOINT_SHA256 = "d3f7fd483552df4be8f5672b66ca2d287dd6457aa04195e391845a0ee95a77f3"
OPPONENT_ID = "cp13-204k-native-512-v1"
# Binds the ranked opponent to its actual weights, constructor and search settings.
RELEASE_SHA256 = "9302217125f76606603edd45025d93e7b4531b3a632566e336880282366789e7"


def release_digest(manifest, weights):
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    for name, array in sorted(weights.items()):
        digest.update(json.dumps([name, array.dtype.str, array.shape]).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


@dataclass
class _Player:
    model: object
    search: SearchConfig
    visits: int
    temperature: float
    lock: Lock
    rng: np.random.Generator

    def get_action_probabilities(self, state):
        from native_backend.poc.search import action_policy, make_batch
        from native_backend.poc.state import pack

        with self.lock:
            batch = make_batch(1, self.search, self.visits)
            batch.set(0, pack(state), self.rng)
            while not batch.done():
                inputs = batch.advance()
                if len(inputs[0]):
                    batch.submit(*self.model.evaluate(*inputs, legal_outputs_only=True))
            return action_policy(batch.result(0), self.temperature)


def load_opponent(artifact_path: Path):
    """Verify the release and PyTorch reference predictions, then share one model."""
    from native_backend.poc.backend import native
    from native_backend.poc.compatibility import require_reference_contract

    require_reference_contract("search")
    with np.load(artifact_path, allow_pickle=False) as archive:
        manifest = json.loads(str(archive["manifest"]))
        weights = {
            key.removeprefix("weight."): archive[key]
            for key in archive.files
            if key.startswith("weight.")
        }
        digest = release_digest(manifest, weights)
        if (
            manifest["opponent_id"] != OPPONENT_ID
            or manifest["checkpoint_sha256"] != CHECKPOINT_SHA256
            or digest != RELEASE_SHA256
        ):
            raise ValueError(f"Unrecognized CP13 release digest {digest}")
        model = native.Model(weights, *manifest["constructor"])
        values, policies = model.evaluate(
            archive["spatial"],
            archive["nonspatial"],
            archive["masks"],
            legal_outputs_only=True,
        )
        for key, actual in (("values", values), ("policies", policies)):
            expected = archive[key]
            if actual.shape != expected.shape or not np.allclose(
                actual, expected, atol=2e-6, rtol=2e-5
            ):
                raise ValueError(f"CP13 native {key} disagree with the reference")
    factory = partial(
        _Player,
        model,
        SearchConfig(**manifest["search"]),
        manifest["visits"],
        manifest["temperature"],
        Lock(),
    )
    factory.match_metadata = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "release_sha256": RELEASE_SHA256,
        "backend": "native",
        "search": manifest["search"],
        "visits": manifest["visits"],
        "temperature": manifest["temperature"],
    }
    return factory
