# Testing & CI Guide

`vllm-torchtpu` runs continuous integration on Buildkite (`.buildkite/pipeline_cpu.yml` and `.buildkite/pipeline_tests.yml`), with each step in a Kubernetes pod: CPU pods for unmarked tests and TPU v7x slices (1x1x1 and 2x2x1) for `tpu_test` and `multichip` tests. A build that sets `CI_EXTRAS=tpu-all` also runs the same TPU tests on TPU v6e slices (1x1 and 2x4), and one that sets `CI_EXTRAS=tpu-v6e` runs them on v6e alone; see `.buildkite/README.md`.

---

## Running Tests Locally

Install the `test` dependency group and the `multimodal` extra before running `pytest`:

```bash
uv pip install --prerelease=allow -e '.[multimodal]' --group vllm --group test
```

The commands below match the exact marker expressions and file filters executed in `.buildkite/pipeline_cpu.yml` (CPU) and `.buildkite/pipeline_tests.yml` (TPU):

### 1. Fast CPU Unit Tests (No TPU Required)

Unmarked unit tests run on CPU using the JAX CPU backend (`CPU_ONLY=1` / `JAX_PLATFORMS=cpu`) and mocked TPU devices:

```bash
JAX_PLATFORMS=cpu pytest tests/ -sv --timeout=600 \
  -m "not tpu_test and not multichip and not nightly"
```

### 2. General Single-Host TPU Tests (2-Chip Queue)

On a TPU VM, run the general `tpu_test` suite (excluding `test_speculative_decoding.py`, which runs in its own dedicated CI step):

```bash
pytest tests/ -sv --timeout=600 \
  --ignore=tests/entrypoints/llm/test_speculative_decoding.py \
  -m "tpu_test and not nightly and not multichip"
```

### 3. Multi-Chip TPU Tests (8-Chip Queue)

On an 8-chip (or 8-device TPU v7x) host, run multi-chip distributed and kernel tests:

```bash
pytest tests/ -sv --timeout=600 \
  --ignore=tests/entrypoints/llm/test_speculative_decoding.py \
  -m "not nightly and multichip"
```

### 4. Speculative Decoding TPU Tests

Speculative decoding e2e tests (`tests/entrypoints/llm/test_speculative_decoding.py`) carry a module-level `pytestmark = pytest.mark.tpu_test` and are split across 2-chip and 8-chip steps:

```bash
# 2-chip speculative decoding PR suite
pytest tests/entrypoints/llm/test_speculative_decoding.py -sv --timeout=1800 \
  -m "not nightly and not multichip"

# 8-chip speculative decoding multichip PR suite (e.g. DP + MTP)
pytest tests/entrypoints/llm/test_speculative_decoding.py -sv --timeout=3600 \
  -m "not nightly and multichip"
```

### 5. Omni Multimodal & Diffusion TPU Tests (`tests_omni/`)

These tests do not run on the pinned vLLM: the pinned `vllm-omni` 0.32.0rc1 does not install with vLLM 0.34, so CI skips the `-omni` image build and the Omni test steps. Omni support is moving to vllm-omni-torchtpu. With a vLLM that `vllm-omni` installs against, the command is:

```bash
pytest tests_omni/ -sv --timeout=1200 -m "not nightly and omni"
```

---

## Pytest Markers Reference

Every test in `tests/` and `tests_omni/` is routed to the appropriate CI hardware using the markers registered in `[tool.pytest.ini_options]` in `pyproject.toml`:

| Marker | CI hardware (kube pod) | Description |
| :--- | :--- | :--- |
| *(unmarked)* | CPU pod (`JAX_PLATFORMS=cpu`) | Fast unit tests that do not require physical TPU devices. |
| `@pytest.mark.cpu_test` | CPU pod (`JAX_PLATFORMS=cpu`), like unmarked tests | Tests that declare they need no TPU chip. When every test a `pytest` session selects carries it, `tests/conftest.py` pins JAX to the CPU, so a local run of such tests does not wait for busy chips; a session that also selects device tests is left as it is. |
| `@pytest.mark.tpu_test` | Single-chip pod: v7x 1x1x1 (1 chip, 2 devices); v6e 1x1 (1 chip, 1 device) with `CI_EXTRAS=tpu-all` or `tpu-v6e` | Tests that require physical TPU hardware (`torch.device("tpu")`). Both chips run the same tests, so a test that needs 2 devices must either carry `multichip` or skip itself when fewer are present. Check the device count in a fixture or the test body, not in a module-level `skipif` (see `pytest_collection_finish` in `tests/conftest.py`). |
| `@pytest.mark.multichip` | Multi-chip pod: v7x 2x2x1 (4 chips, 8 devices); v6e 2x4 (8 chips, 8 devices) with `CI_EXTRAS=tpu-all` or `tpu-v6e` | Tests that need more devices than the single-chip pod has (e.g., TP/EP/DP collectives). |
| `@pytest.mark.spawns_tpu_workers` | Multi-chip TPU slice | Tests that spawn a `torch.distributed.run` worker group spanning the TPU slice; ordered by `tests/conftest.py` to run before any in-process TPU test in the same `pytest` session. |
| `@pytest.mark.nightly` | Nightly CI workflow (`NIGHTLY=1`) | Long-running or full-checkpoint tests excluded from per-PR CI gates. Must still be combined with `tpu_test` or `multichip` if TPU hardware is required. |
| `@pytest.mark.omni` | Skipped in CI on the pinned vLLM (was TPU v7x 1x1x1 on the `-omni` image) | Tests that run `vllm-omni` multimodal and diffusion models (`tests_omni/`). |

---

## Buildkite Pipeline Architecture

The details below are included directly from `.buildkite/README.md`:

---8<--- ".buildkite/README.md:3"

---

## Pre-Commit & Static Analysis Gates

Every pull request is gated by `.pre-commit-config.yaml`. Run all checks locally before pushing:

```bash
pre-commit run --all-files
```

Key repository hooks:

- **`ruff-check` & `ruff-format`**: Enforces PEP 8 formatting (88-column line width) and import sorting.
- **`pyrefly`**: Runs static type checking (`[tool.pyrefly]` in `pyproject.toml`)—see [Type Checking](type_checking.md).
- **`pymarkdown`**: Automatically formats Markdown files.
- **`check-env-reads`**: Verifies that all environment variable reads go through `src/vllm_torchtpu/envs.py`.
- **`check-b023-baseline`**: Verifies that Pallas kernel files under `src/vllm_torchtpu/kernels/` do not introduce unintended loop-variable closures.
