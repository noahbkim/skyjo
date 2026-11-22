"""Status: experimental. Purpose: Audit and time equivalent inference backends.
Promote when: the CPU evaluator has a maintained model-export contract.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "reference/src"))
import numpy as np
import torch
import typer
from skyjo.experiments.contestants import load_model

from poc.inference import Inference


def diagnose(output: Path = Path("results/inference.json")):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    corpus = np.load("results/smoke.0.native.npz")
    inputs = tuple(
        np.ascontiguousarray(corpus[k][:1024])
        for k in ("spatial", "nonspatial", "mask")
    )
    records = []
    errors = []
    for checkpoint in ("checkpoint.pth", "rich-checkpoint.pth"):
        model = load_model(Path("inputs") / checkpoint)
        backends = {
            "eager": Inference(model),
            "traced": Inference(model, backend="traced"),
            "specialized": Inference(model, backend="native"),
        }
        expected = backends["eager"](*inputs)
        for name, backend in backends.items():
            actual = backend(*inputs)
            error = {
                "checkpoint": checkpoint,
                "backend": name,
                "max_value_error": float(np.max(np.abs(expected[0] - actual[0]))),
                "max_policy_error": float(np.max(np.abs(expected[1] - actual[1]))),
            }
            errors.append(error)
            print(json.dumps(error), flush=True)
            np.testing.assert_allclose(actual[0], expected[0], atol=2e-6, rtol=2e-5)
            np.testing.assert_allclose(actual[1], expected[1], atol=2e-6, rtol=2e-5)
            for batch in (1, 4, 16, 64, 256):
                data = tuple(x[:batch] for x in inputs)
                for _ in range(3):
                    backend(*data)
                repeats = max(8, 1024 // batch)
                wall = time.perf_counter()
                cpu = time.process_time()
                for _ in range(repeats):
                    backend(*data)
                wall = time.perf_counter() - wall
                cpu = time.process_time() - cpu
                records.append(
                    {
                        "checkpoint": checkpoint,
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "backend": name,
                        "batch": batch,
                        "calls": repeats,
                        "wall_seconds": wall,
                        "cpu_seconds": cpu,
                        "states_per_second": batch * repeats / wall,
                        "prepare_seconds": backend.prepare_seconds,
                    }
                )
                print(json.dumps(records[-1]), flush=True)
        output.write_text(
            json.dumps({"errors": errors, "records": records}, indent=2) + "\n"
        )


if __name__ == "__main__":
    typer.run(diagnose)
