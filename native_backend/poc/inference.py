"""Explicit inference backends sharing current-player value/policy arrays."""

import time
from enum import Enum

import numpy as np
import torch

from skyjo.learning.predictor import LocalPredictor
from skyjo.search.evaluator import Prediction


class Core(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, spatial, nonspatial, mask):
        output = self.model(spatial, nonspatial, mask)
        return output.value, torch.softmax(output.policy_logits, -1)


class InferenceBackend(str, Enum):
    TORCH = "torch"
    NATIVE = "native"
    TRACED = "traced"


class Inference:
    """CPU evaluator; native weights are an immutable snapshot of this model.

    `torch` accepts new model architectures without native-kernel changes.
    `native` requires a reviewed export contract and verifies the first real
    observation batch against PyTorch. No backend silently falls back to another.
    `traced` is retained as an explicit benchmark ablation.
    """

    def __init__(self, model, *, backend: str = "torch"):
        self.backend = InferenceBackend(backend)
        self.core = Core(model.eval()).eval()
        self.seconds = 0.0
        self.calls = 0
        self.positions = 0
        self.native = None
        self.verification = None
        start = time.perf_counter()
        if self.backend == InferenceBackend.NATIVE:
            from .model_export import export_model

            self.native = export_model(model)
        elif self.backend == InferenceBackend.TRACED:
            example = (
                torch.zeros(2, 2, 3, 4, 17),
                torch.zeros(2, 69),
                torch.ones(2, 28),
            )
            with torch.inference_mode():
                self.core = torch.jit.freeze(
                    torch.jit.trace(self.core, example, check_trace=False)
                )
                for _ in range(4):
                    self.core(*example)
        self.prepare_seconds = time.perf_counter() - start

    def _torch(self, arrays):
        values, policies = self.core(*(torch.from_numpy(x) for x in arrays))
        return values.numpy(), policies.numpy()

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


class ReferenceInference(LocalPredictor):
    """Inference-only ablation with reference encoding/search and a frozen graph."""

    def __init__(self, model, traced):
        super().__init__(model, 512, fixed_eval_mode=True)
        self.inference = Inference(model, backend="traced" if traced else "torch")

    def evaluate(self, states):
        from skyjo.learning.batches import states_to_batch

        batch = states_to_batch(states)
        values, policies = self.inference(
            batch.spatial_inputs, batch.non_spatial_inputs, batch.action_masks
        )
        return [
            Prediction(np.roll(v, s.turn % 2), p)
            for s, v, p in zip(states, values, policies, strict=True)
        ]
