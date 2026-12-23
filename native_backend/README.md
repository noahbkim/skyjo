# Native CPU self-play

## Terminal play

The bundled CP13 matchup builds the C++ backend on the first **Play** and
reuses it for later games. macOS needs the Xcode Command Line Tools
(`xcode-select --install`) and uses the system Accelerate framework. On Linux,
install a C++17 compiler, CBLAS headers and a BLAS library linkable with
`-lblas`. The build uses `CXX` if set, otherwise `c++`.

The compiled library lives in the user's cache under `skyjo/native`.
The UI selects the build for the current sources, platform, Python ABI,
NumPy and PyTorch versions. If the build is unavailable, the default matchup
reports the reason and plays with PyTorch. To require C++, select **Native
C++ / CPU** in the search seat's settings.

## Experiments and tests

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
model. Use `--save-replay` for benchmark output. For training, use
[`run_selfplay.py generate --backend native`](../docs/continuous-selfplay.md).
It writes a recoverable replay bank. The [old parallel exporter](https://github.com/noahbkim/skyjo/blob/7ad5cd08fee76c7155a770cfa3e636d2cc174037/native_backend/generate.py)
wrote separate benchmark arrays that the bank cannot read.

For a continuation, run `uv run python native_backend/run_native_training.py
--prepare-only CONFIG RUNS_DIR AUDIT_DIR` to record the checkpoint and replay
hashes, then repeat the command without `--prepare-only` to train.

The C++ code in `poc/native/` implements two-player sampled-chance PUCT.
The native trainer passes its worker and replay checks directly to the Python
training loop. Use `--inference-backend torch` for PyTorch inference or
`--inference-backend native` for the C++ evaluator on supported models.
Both use the same replay targets and fitting code as the default trainer.

`poc/reference_contract.json` pins the Python modules mirrored in C++. When
their behavior changes, update the native implementation and differential
tests before refreshing the affected hashes. Rebuild after editing C++ sources.
