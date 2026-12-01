# Native CPU self-play

From the root of a clean checkout, build and test with the project's Python environment.
The build uses a C++17 compiler and BLAS (Accelerate on macOS).

```sh
uv sync --locked --group dev
uv run python native_backend/build.py
uv run pytest -q native_backend/tests
uv run python native_backend/bench.py --variant native-all --games 2 --concurrency 2 --iterations 8
```

`bench.py` defaults to comparing Python search with PyTorch inference
(`reference`) against C++ search and inference (`native-all`). Include
`--variant reference,native,native-all` to also measure C++ search with eager
PyTorch inference. Pass `--checkpoint` to replace the bundled 9.9k-parameter
model. `generate.py` writes replay shards. Both commands default to `.runs/`.

For a continuation, run `uv run python native_backend/run_native_training.py
--prepare-only CONFIG RUNS_DIR AUDIT_DIR` to record the checkpoint and replay
hashes, then repeat the command without `--prepare-only` to train.

The C++ code in `poc/native/` implements two-player sampled-chance PUCT.
`poc/training.py` connects native actors to the Python learner. Use
`native_actors("torch")` for PyTorch inference or `native_actors("native")`
for the C++ evaluator on supported models. Replay targets and fitting use
the same Python code as the default trainer.

`poc/reference_contract.json` pins the Python modules mirrored in C++. When
their behavior changes, update the native implementation and differential
tests before refreshing the affected hashes. Rebuild after editing C++ sources.
