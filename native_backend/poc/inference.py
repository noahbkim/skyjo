"""Explicit inference backends sharing current-player value/policy arrays."""

import time
from enum import Enum
from functools import lru_cache

import numpy as np
import torch

from skyjo.experiments.contestants import boundary_for_model
from skyjo.learning.boundary_inference import fixed_seat_values
from skyjo.learning.score_surface import SmoothScoreSurface


def cached_boundary(model):
    """Cache only the frozen head value; search still samples each settlement."""
    if model is None:
        return None
    if isinstance(model, SmoothScoreSurface):
        from .backend import native

        return native.SmoothScoreSurface(model.parameters)

    @lru_cache(maxsize=65_536)
    def evaluate(score0, score1, starter):
        credits = fixed_seat_values(model, [(score0, score1)], [starter])
        return tuple(map(float, credits[0]))

    return evaluate


class InferenceBackend(str, Enum):
    TORCH = "torch"
    NATIVE = "native"


class Inference:
    """CPU evaluator; native weights are an immutable snapshot of this model.

    `torch` accepts new model architectures without native-kernel changes.
    `native` requires a reviewed export contract and verifies the first real
    observation batch against PyTorch. No backend silently falls back to another.
    """

    def __init__(self, model, *, backend: str = "torch", boundary_checkpoint=None):
        self.backend = InferenceBackend(backend)
        self.model = model.eval()
        self.boundary = cached_boundary(boundary_for_model(model, boundary_checkpoint))
        self.seconds = 0.0
        self.calls = 0
        self.positions = 0
        self.native = None
        self.verification = None
        start = time.perf_counter()
        if self.backend == InferenceBackend.NATIVE:
            from .model_export import export_model

            self.native = export_model(model)
        self.prepare_seconds = time.perf_counter() - start

    def _torch(self, arrays):
        output = self.model(*(torch.from_numpy(x) for x in arrays))
        return (
            output.value.numpy(),
            torch.softmax(output.policy_logits, -1).numpy(),
            getattr(output, "auxiliary_outputs", {}),
        )

    def __call__(self, spatial, nonspatial, masks):
        values, policies, _ = self.evaluate(spatial, nonspatial, masks)
        return values, policies

    @torch.inference_mode()
    def evaluate(self, spatial, nonspatial, masks, *, include_auxiliaries=False):
        """Optionally read the PyTorch auxiliary heads for an interactive root."""
        start = time.perf_counter()
        arrays = spatial, nonspatial, masks
        auxiliary_outputs = {}
        if self.native is None:
            values, policies, auxiliary_outputs = self._torch(arrays)
        else:
            values, policies = self.native.evaluate(*arrays)
            if self.verification is None and len(spatial):
                check_start = time.perf_counter()
                expected_values, expected_policies, auxiliary_outputs = self._torch(
                    arrays
                )
                expected = expected_values, expected_policies
                for name, actual, reference in zip(
                    ("value", "policy"), (values, policies), expected, strict=True
                ):
                    if not np.allclose(actual, reference, atol=2e-6, rtol=2e-5):
                        raise ValueError(
                            f"Native {name} verification failed; choose backend='torch' "
                            "and review the export before generating games"
                        )
                self.verification = {
                    "positions": len(spatial),
                    "max_value_error": float(np.max(np.abs(values - expected[0]))),
                    "max_policy_error": float(np.max(np.abs(policies - expected[1]))),
                    "seconds": time.perf_counter() - check_start,
                }
            elif include_auxiliaries and self.model.auxiliary_heads:
                _, _, auxiliary_outputs = self._torch(arrays)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        self.positions += len(spatial)
        return values, policies, auxiliary_outputs if include_auxiliaries else {}
