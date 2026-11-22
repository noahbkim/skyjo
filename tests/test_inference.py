from pathlib import Path

import numpy as np
import pytest
import torch
from skyjo.experiments.contestants import load_model
from skyjo.learning.batches import states_to_batch
from test_search import positions

from poc.inference import Inference


@pytest.mark.parametrize("checkpoint", ["checkpoint.pth", "rich-checkpoint.pth"])
def test_specialized_and_traced_predictions_preserve_checkpoint_outputs(checkpoint):
    torch.set_num_threads(1)
    model = load_model(Path(__file__).resolve().parents[1] / "inputs" / checkpoint)
    b = states_to_batch(positions())
    arrays = (b.spatial_inputs, b.non_spatial_inputs, b.action_masks)
    reference = Inference(model)
    for fast in (Inference(model, traced=True), Inference(model, native=True)):
        for batch in (1, 7, 24):
            data = tuple(x[:batch] for x in arrays)
            expected = reference(*data)
            actual = fast(*data)
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)
