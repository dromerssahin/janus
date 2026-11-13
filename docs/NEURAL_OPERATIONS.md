# Neural Operations

Janus isolates experimental neural tabular generation (CTGAN/TVAE) behind a narrow CLI boundary (`crates/janus/src/neural.rs`) invoking `scripts/neural_bridge.py` via `uv run`. This keeps the Rust core free of Python and LibTorch runtime dependencies.

## GPU Setup and Version Pinning

### PyTorch Version Pinning

- **Validated**: PyTorch `2.7.0` is validated for both the Python bridge and the experimental Rust `tch 0.20.0` probe.
- **Rejected**: PyTorch `2.7.1` is rejected by `tch 0.20.0` version checks. Do not bypass `tch` version checks or upgrade PyTorch to `2.7.1` in environments shared with `tch` probes.

### CUDA Availability Checks

In `scripts/neural_bridge.py:92-93`, CUDA is enabled only when both requested in config (`cuda: true`) and reported available by PyTorch:

```python
cuda_requested = bool(cfg.get("cuda", False))
use_cuda = cuda_requested and torch.cuda.is_available()
```

Verify CUDA availability in the `uv` environment before launching GPU runs:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## CPU vs. GPU Reproducibility Limits

- **CPU**: Deterministic seeding produces reproducible results on the same host, software versions, and thread configuration.
- **GPU (CUDA)**: Even with deterministic flags enabled, CUDA kernels, cuDNN algorithm selection, and floating-point reduction order can vary across GPU architectures, driver versions, and CUDA toolkit releases.
- **Cross-platform**: A seed alone does not guarantee identical outputs across CPU and GPU or across different hardware/OS environments. Always record `software_version`, `environment`, and `cuda` status in the manifest.

## Seed Handling

`set_deterministic_seeds(seed)` (`scripts/neural_bridge.py:33-45`) configures all relevant RNGs and determinism flags before model initialization (`scripts/neural_bridge.py:214`, `scripts/neural_bridge.py:235`):

- `os.environ["PYTHONHASHSEED"] = str(seed)` (`scripts/neural_bridge.py:35`)
- `random.seed(seed)` (`scripts/neural_bridge.py:36`)
- `np.random.seed(seed)` (`scripts/neural_bridge.py:37`)
- `torch.manual_seed(seed)` (`scripts/neural_bridge.py:38`)
- `torch.cuda.manual_seed_all(seed)` when `torch.cuda.is_available()` (`scripts/neural_bridge.py:39-40`)
- `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False` (`scripts/neural_bridge.py:41-42`)
- `torch.use_deterministic_algorithms(True, warn_only=True)` (`scripts/neural_bridge.py:45`) — `warn_only=True` avoids crashing on PyTorch ops that lack deterministic kernels while enforcing determinism wherever supported.

## Conditioning Policies

For the experimental neural candidate:
- **Log-frequency (default)**: Preserves the historical comparator baseline. Use this as the default for comparability across runs.
- **Empirical-frequency**: Use only for bounded diagnostics when comparing conditioning behavior. Keep fit and sample policies aligned, and record the active policy alongside seeds and environment metadata in aggregate reports.
- Do not treat changes in conditioning, ordinal encoding, or softmax decoding as clinical validation.

## Known Limitation: Aggregate-Only Violation for Restricted Sources

`run_neural_bridge` (`crates/janus/src/neural.rs:273-315`) writes `config.json`, `samples.csv`, `model.pkl`, and `neural_manifest.json` into `work_dir` (`crates/janus/src/neural.rs:290-293`).

- **Limitation**: Writing `samples.csv` (synthetic patient rows) and `model.pkl` (fitted model) to disk violates aggregate-only data-use terms for restricted sources (such as EARLYDRAIN, where patient rows, synthetic rows, and fitted models must remain in memory).
- **Status**: Planned for **Phase 5 refactor** to support in-memory streaming/IPC without writing `samples.csv` or `model.pkl` to disk. Until then, do not run `run_neural_bridge` on restricted-source data outside explicitly permitted local directories.

## Troubleshooting

- **Bridge script not found**: `resolve_bridge_script` (`crates/janus/src/neural.rs:220-265`) searches `--bridge-script`, `JANUS_NEURAL_BRIDGE`, `./scripts/neural_bridge.py`, ancestor directories, and the compile-time workspace root. Pass `--bridge-script` or set `JANUS_NEURAL_BRIDGE` if running from outside the repository.
- **`uv` environment issues**: Ensure `uv` is installed and on `PATH`. Run `uv sync` in the project root containing `pyproject.toml` if dependencies (`torch`, `ctgan`, `pandas`, `numpy`) are missing.
- **LibTorch unavailable / `tch` version mismatch**: Keep `PyTorch == 2.7.0` when running `tch 0.20.0` probes. Offline environments without cached `tch`/LibTorch wheels cannot build or run the standalone `tch` probe; use `scripts/neural_bridge.py` via `uv` instead.
- **CTGAN `pac` divisibility error**: `scripts/neural_bridge.py:107-110` requires `pac > 0` and `batch_size % pac == 0` (defaults: `batch_size=500`, `pac=10`). Adjust `batch_size` or `pac` in `NeuralGeneratorConfig` (`crates/janus/src/neural.rs:59-98`).
