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

Unmarked unit tests run on CPU using the JAX CPU backend (`CPU_ONLY=1` / `JAX_PLATFORMS=cpu`) and mocked TPU devices. The PR step leaves out the experimental model-folder tests (see section 5):

```bash
JAX_PLATFORMS=cpu pytest tests/ -sv --timeout=600 \
  --ignore-glob='tests/models/*/experimental' \
  -m "not tpu_test and not multichip and not nightly"
```

### 2. Single-Host TPU Tests (2-Chip Queue)

Single-chip `tpu_test` suites split into three non-experimental steps in CI: General (core tests excluding `tests/kernels/`, `tests/entrypoints/`, and experimental model-folder tests from section 5), Kernels (`tests/kernels/`), and Entrypoints (`tests/entrypoints/` excluding `test_speculative_decoding.py`, see section 4):

```bash
# General (models, layers, runner, core)
pytest tests/ -sv --timeout=600 \
  --ignore=tests/kernels \
  --ignore=tests/entrypoints \
  --ignore-glob='tests/models/*/experimental' \
  -m "tpu_test and not nightly and not multichip"

# Kernels
pytest tests/kernels/ -sv --timeout=600 \
  -m "tpu_test and not nightly and not multichip"

# Entrypoints (excluding speculative decoding)
pytest tests/entrypoints/ -sv --timeout=600 \
  --ignore=tests/entrypoints/llm/test_speculative_decoding.py \
  -m "tpu_test and not nightly and not multichip"
```

### 3. Multi-Chip TPU Tests (8-Chip Queue)

On an 8-chip (or 8-device TPU v7x) host, run multi-chip distributed, entrypoint, and kernel tests (excluding `test_speculative_decoding.py` and experimental model-folder tests; unlike General, Multichip still includes `tests/kernels/` and `tests/entrypoints/`):

```bash
pytest tests/ -sv --timeout=600 \
  --ignore=tests/entrypoints/llm/test_speculative_decoding.py \
  --ignore-glob='tests/models/*/experimental' \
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

### 5. Experimental Model-Folder Tests

Tests under `tests/models/<model>/experimental/` belong to the Experimental tier and run in non-blocking (`soft_fail`) steps of their own: "Unit Tests - Experimental Models - CPU", "Unit Tests - Experimental Models" and "Unit Tests - Experimental Multichip", each in a (PR) and a (Nightly) version. A failure there shows in the build but does not fail it. The (PR) steps are created only when the build's changes touch `src/vllm_torchtpu/models/*/experimental/`, `tests/models/*/experimental/` or the pipeline files that define the steps (or when the changes cannot be read); the (Nightly) steps run on every nightly build. See `.buildkite/README.md` for the full rules. Tests in other `experimental/` directories, such as `tests/kernels/experimental/`, are shared tests and run in the blocking steps above.

```bash
# CPU step
JAX_PLATFORMS=cpu pytest tests/models/*/experimental/ -sv --timeout=600 \
  -m "not tpu_test and not multichip and not nightly"

# Single-chip TPU step
pytest tests/models/*/experimental/ -sv --timeout=600 \
  -m "tpu_test and not nightly and not multichip"

# Multi-chip TPU step
pytest tests/models/*/experimental/ -sv --timeout=600 \
  -m "not nightly and multichip"
```

### 6. Omni Multimodal & Diffusion TPU Tests

Tests for `vllm-omni` multimodal and diffusion models live in the [`vllm-omni-torchtpu`](https://github.com/vllm-project/vllm-omni-torchtpu) repository.

---

## Pytest Markers Reference

CI routes every test in `tests/` to the target hardware using the markers registered in `[tool.pytest.ini_options]` in `pyproject.toml`:

| Marker | CI hardware (kube pod) | Description |
| :--- | :--- | :--- |
| *(unmarked)* | CPU pod (`JAX_PLATFORMS=cpu`) | Fast unit tests that do not require physical TPU devices. |
| `@pytest.mark.tpu_test` | Single-chip pod: v7x 1x1x1 (1 chip, 2 devices); v6e 1x1 (1 chip, 1 device) with `CI_EXTRAS=tpu-all` or `tpu-v6e` | Tests that require physical TPU hardware (`torch.device("tpu")`). Both chips run the same tests, so a test that needs 2 devices must either carry `multichip` or skip itself when fewer are present. Check the device count in a fixture or the test body, not in a module-level `skipif` (see `pytest_collection_finish` in `tests/conftest.py`). |
| `@pytest.mark.multichip` | Multi-chip pod: v7x 2x2x1 (4 chips, 8 devices); v6e 2x4 (8 chips, 8 devices) with `CI_EXTRAS=tpu-all` or `tpu-v6e` | Tests that need more devices than the single-chip pod has (e.g., TP/EP/DP collectives). |
| `@pytest.mark.spawns_tpu_workers` | Multi-chip TPU slice | Tests that spawn a `torch.distributed.run` worker group spanning the TPU slice; ordered by `tests/conftest.py` to run before any in-process TPU test in the same `pytest` session. |
| `@pytest.mark.nightly` | Nightly CI workflow (`NIGHTLY=1`) | Long-running or full-checkpoint tests excluded from per-PR CI gates. Must still be combined with `tpu_test` or `multichip` if TPU hardware is required. |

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
