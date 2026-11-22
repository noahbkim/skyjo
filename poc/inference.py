"""Eager and frozen-graph inference for the *same* checkpoint and observations."""

import time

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


class Inference:
    def __init__(self, model, *, traced=False, native=False):
        self.core = Core(model.eval()).eval()
        self.seconds = 0.0
        self.calls = 0
        self.positions = 0
        self.prepare_seconds = 0.0
        self.native = None
        if native:
            from skyjo.learning.skynet import (
                EquivariantSkyNet,
                RichBoardEquivariantSkyNet,
                RichEquivariantSkyNet,
            )

            from . import _native

            if type(model) not in (
                EquivariantSkyNet,
                RichEquivariantSkyNet,
                RichBoardEquivariantSkyNet,
            ):
                raise ValueError("Unsupported model for specialized native inference")
            start = time.perf_counter()
            self.native = _native.Model(
                {
                    name: t.detach().contiguous().numpy()
                    for name, t in model.state_dict().items()
                },
                model.embedding_dimensions,
                model.global_state_embedding_dimensions,
                model.num_heads,
                isinstance(model, RichEquivariantSkyNet),
                isinstance(model, RichBoardEquivariantSkyNet),
                model.policy_normalization == "groups",
            )
            self.prepare_seconds = time.perf_counter() - start
        if traced:
            start = time.perf_counter()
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

    @torch.inference_mode()
    def __call__(self, spatial, nonspatial, masks):
        start = time.perf_counter()
        if self.native is not None:
            values, policies = self.native.evaluate(spatial, nonspatial, masks)
        else:
            values, policies = self.core(
                torch.from_numpy(spatial),
                torch.from_numpy(nonspatial),
                torch.from_numpy(masks),
            )
            values, policies = values.numpy(), policies.numpy()
        self.seconds += time.perf_counter() - start
        self.calls += 1
        self.positions += len(spatial)
        return values, policies


class ReferenceInference(LocalPredictor):
    """Inference-only ablation with reference encoding/search and a frozen graph."""

    def __init__(self, model, traced):
        super().__init__(model, 512, fixed_eval_mode=True)
        self.inference = Inference(model, traced=traced)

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
