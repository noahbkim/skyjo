"""Explicit inference backends sharing current-player value/policy arrays."""

import time
from enum import Enum

import numpy as np
import torch


class InferenceBackend(str, Enum):
    TORCH = "torch"
    NATIVE = "native"


class Inference:
    """CPU evaluator; native weights are an immutable snapshot of this model.

    `torch` accepts new model architectures without native-kernel changes.
    `native` requires a reviewed export contract and verifies the first real
    observation batch against PyTorch. No backend silently falls back to another.
    """

    def __init__(self, model, *, backend: str = "torch"):
        self.backend = InferenceBackend(backend)
        self.model = model.eval()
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
        return output.value.numpy(), torch.softmax(output.policy_logits, -1).numpy()

    @torch.inference_mode()
    def __call__(self, spatial, nonspatial, masks):
        start = time.perf_counter()
        arrays = spatial, nonspatial, masks
        if self.native is None:
            values, policies = self._torch(arrays)
        else:
            values, policies = self.native.evaluate(*arrays)
            if self.verification is None and len(spatial):
                check_start = time.perf_counter()
                expected = self._torch(arrays)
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
        self.seconds += time.perf_counter() - start
        self.calls += 1
        self.positions += len(spatial)
        return values, policies
