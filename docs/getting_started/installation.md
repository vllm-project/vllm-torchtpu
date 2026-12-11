# Installation

`vllm-torchtpu` is a platform plugin for [vLLM](https://docs.vllm.ai/) that enables PyTorch-native LLM and multimodal serving on Google Cloud TPUs via `torch_tpu` and custom JAX/Pallas kernels.

---

## Interactive Installation Generator

Choose your preferred installation method below:

<div class="command-generator-container">
  <div class="cg-row">
    <div class="cg-label">1. Installation Method</div>
    <div class="cg-options">
      <button type="button" class="cg-btn active" data-group="method" data-val="uv_pip" aria-pressed="true">PyPI Wheel (Recommended)</button>
      <button type="button" class="cg-btn" data-group="method" data-val="source" aria-pressed="false">Editable Source Install</button>
      <button type="button" class="cg-btn" data-group="method" data-val="docker" aria-pressed="false">Docker Container</button>
    </div>
  </div>
  <div class="cg-row" id="docker-image-group" style="display: none;">
    <div class="cg-label">2. Container Type</div>
    <div class="cg-options">
      <button type="button" class="cg-btn active" data-group="docker_img" data-val="latest" aria-pressed="true">Release Image (:latest)</button>
      <button type="button" class="cg-btn" data-group="docker_img" data-val="nightly" aria-pressed="false">Nightly Image (:nightly)</button>
    </div>
  </div>
  <div class="cg-output-container">
    <div class="cg-instructions" id="cg-output-instructions"></div>
    <div class="highlight"><pre><code id="cg-output-command"></code></pre></div>
  </div>
</div>

---

## Prerequisites

- **`x86_64` Linux**. The `torch-tpu`, `libtpu` and `vllm-torchtpu` wheels on PyPI and the published Docker images are `x86_64` only. CI does not cover `aarch64`.
- **Python 3.12** (`>=3.12,<3.13`). Pre-built `tpu-sync-torch` (`x86_64` only) and `torch_tpu` wheels target CPython 3.12.
- **`libibverbs.so.1`** (`x86_64`). The `tpu-sync-torch` extension (installed on `x86_64` only; required for Raiden disaggregated serving and host KV offload) links it and fails to import without it. The project's Docker image installs it; on a host or in a container that lacks it, install your distribution's `libibverbs1` package (for example `apt-get install libibverbs1`).
- We recommend using `uv` for installing dependencies as it is significantly faster than standard `pip`.

---

## Package Architecture (`vllm-torchtpu` vs. `vllm-torchtpu-core`)

- **`pip install vllm-torchtpu`** (Combined PyPI package): Installs `site-packages/vllm/` (provides `import vllm` and the `vllm` CLI, built with `VLLM_TARGET_DEVICE="empty"`), and automatically pulls `vllm-torchtpu-core` as a dependency.
- **`pip install vllm-torchtpu-core`** (OOT Plugin package built from this repo): Installs `site-packages/vllm_torchtpu/` (`import vllm_torchtpu`), which is automatically discovered and loaded by `vllm` via the `vllm.platform_plugins` entry point—you still run `vllm serve` or `import vllm` in user code. `vllm` is **not** a core dependency of `vllm-torchtpu-core`; for source installs, `--group vllm` builds `vllm` from source.

```text
+----------------------------------------------------------------------------+
|  PyPI Package: vllm-torchtpu  (Combined Wrapper Wheel)                     |
|  * Installs: `site-packages/vllm/`  -->  `import vllm` / `vllm serve`      |
|  * Upstream vLLM built with VLLM_TARGET_DEVICE="empty"                     |
|  * Discovers OOT plugin via `vllm.platform_plugins` entry point            |
|                                                                            |
|  +----------------------------------------------------------------------+  |
|  |  PyPI Package: vllm-torchtpu-core  (OOT Plugin Wheel — This Repo)    |  |
|  |  * Installs: `site-packages/vllm_torchtpu/`  (auto-loaded by vLLM)   |  |
|  |  * Entry point: `torchtpu = "vllm_torchtpu.platforms:..."`           |  |
|  |  * Requires TPU runtime dependencies:                                |  |
|  |    torch (CPU), torchvision (CPU), torch-tpu, libtpu,                |  |
|  |    tpu-sync-torch (x86_64 only; needed for P/D & host KV offload)    |  |
|  +----------------------------------------------------------------------+  |
+----------------------------------------------------------------------------+
  ^
  +-- Repo source install (`-e . --group vllm`):
      Installs `vllm-torchtpu-core` from source + builds pinned upstream
      `vllm` from Git via PEP 735 `[dependency-groups]`.
```

!!! note "Why the PyTorch CPU index (`https://download.pytorch.org/whl/cpu`) is required"
    On Linux `x86_64`, default PyPI (`pypi.org`) serves `torch` and `torchvision` wheels compiled with CUDA, which pulls gigabytes of unnecessary `nvidia-*` runtime dependencies onto TPU hosts. Setting `UV_TORCH_BACKEND=cpu` (or `pyproject.toml`'s `[tool.uv.sources]` for `uv`) or passing `--extra-index-url https://download.pytorch.org/whl/cpu` (for `pip`) routes `torch` and `torchvision` to the official PyTorch CPU wheel index while resolving all other dependencies (including `torch-tpu`, `libtpu`, and `tpu-sync-torch`) from public PyPI.

---

## Option 1: Install from PyPI ([`vllm-torchtpu`](https://pypi.org/project/vllm-torchtpu/))

For standard usage without modifying source code, install the pre-built [`vllm-torchtpu`](https://pypi.org/project/vllm-torchtpu/) package directly from PyPI (this automatically installs both `vllm` and [`vllm-torchtpu-core`](https://pypi.org/project/vllm-torchtpu-core/)):

### Using `uv` (Recommended)

```bash
uv venv --python 3.12 ~/uv_venv
source ~/uv_venv/bin/activate

# Route torch and torchvision to the PyTorch CPU index
export UV_TORCH_BACKEND=cpu

uv pip install vllm-torchtpu
```

### Using `pip`

```bash
python3.12 -m venv ~/pip_venv --symlinks
source ~/pip_venv/bin/activate
pip install --upgrade pip

pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  vllm-torchtpu
```

---

## Option 2: Install from `vllm-torchtpu` Repository (`--group vllm`)

To install `vllm-torchtpu-core` from a local clone of this repository and automatically build the pinned `vllm` commit from source via `--group vllm`:

### Using `uv` (Recommended)

`pyproject.toml` configures the `pytorch-cpu` index (`https://download.pytorch.org/whl/cpu`) for `torch` and `torchvision`, and pins compatible `torch-tpu`, `jax`, `libtpu`, and `vllm` versions automatically.

```bash
# 1. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# 2. Clone vllm-torchtpu and sync the environment (including the vllm group)
git clone https://github.com/vllm-project/vllm-torchtpu.git
cd vllm-torchtpu
VLLM_TARGET_DEVICE=empty uv sync --group vllm

# 3. Activate the virtual environment
source .venv/bin/activate
```

To install in editable mode with test and development dependencies:

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
export UV_TORCH_BACKEND=cpu
VLLM_TARGET_DEVICE=empty uv pip install -e '.[multimodal]' --group vllm --group test
```

### Using `pip`

If using standard `pip` (`pip >= 25.1` for `--group` support), pass `--extra-index-url https://download.pytorch.org/whl/cpu` so `torch` and `torchvision` resolve to CPU wheels rather than default PyPI's CUDA wheels:

```bash
python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip

git clone https://github.com/vllm-project/vllm-torchtpu.git
cd vllm-torchtpu

VLLM_TARGET_DEVICE=empty pip install -e . --group vllm \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

---

## Option 3: Install `vllm` and `vllm-torchtpu-core` Separately (Cross-Repo Development)

Follow these steps when developing or debugging both `vllm` and `vllm-torchtpu-core` in separate local checkouts (or installing `vllm-torchtpu-core` without `--group vllm`). Currently, `vllm==0.34.0` is supported.

### Using `uv` (Recommended)

```bash
uv venv --python 3.12 ~/uv_venv
source ~/uv_venv/bin/activate
export UV_TORCH_BACKEND=cpu

# 1. Clone and install vLLM in editable mode (with common dependencies)
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git ~/vllm
VLLM_TARGET_DEVICE="empty" uv pip install -e ~/vllm

# 2. Clone and install vllm-torchtpu-core only (without --group vllm)
git clone https://github.com/vllm-project/vllm-torchtpu.git ~/vllm-torchtpu && cd ~/vllm-torchtpu
uv pip install -e .
```

*(Or install `vllm-torchtpu-core` from PyPI instead of step 2: `uv pip install vllm-torchtpu-core`)*

### Using `pip`

```bash
python3.12 -m venv ~/pip_venv --symlinks
source ~/pip_venv/bin/activate
pip install --upgrade pip

# 1. Clone and install vLLM in editable mode (with common dependencies)
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git ~/vllm
VLLM_TARGET_DEVICE="empty" pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -e ~/vllm

# 2. Clone and install vllm-torchtpu-core only (without --group vllm)
git clone https://github.com/vllm-project/vllm-torchtpu.git ~/vllm-torchtpu && cd ~/vllm-torchtpu
pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -e .
```

*(Or install `vllm-torchtpu-core` from PyPI instead of step 2: `pip install --extra-index-url https://download.pytorch.org/whl/cpu vllm-torchtpu-core`)*

!!! tip "Why `VLLM_TARGET_DEVICE=empty`?"
    `vllm-torchtpu-core` registers itself through vLLM's out-of-tree platform plugin entry points (`vllm.platform_plugins` and `vllm.general_plugins`). Installing `vllm` with `VLLM_TARGET_DEVICE=empty` skips CUDA C++ extension compilation while keeping all Python server and engine entrypoints editable.

---

## Optional Dependency Groups & Extras

| Flag | Purpose |
| :--- | :--- |
| `--group vllm` | Installs pinned upstream `vllm` (`v0.34.0`) from source. |
| `--group test` | Installs `pytest`, `pytest-mock`, `pytest-cov`, `parameterized`, and `vllm_test_utils`. |
| `--extra multimodal` | Installs PyAV, SciPy, SoundFile, soxr, `mistral_common[audio]`, and TorchAudio for audio decoding and resampling. |
| `--extra benchmarking` | Installs `lm-eval`, `evalscope`, `datasets`, and `runai-model-streamer[gcs]`. |
| `--extra omni` | Does not install with vLLM 0.34: the pinned `vllm-omni` 0.32.0rc1 needs an older vLLM. Omni support is moving to vllm-omni-torchtpu. |
| `--group omni-git` | Source of `vllm-omni` 0.32.0rc1 for `--extra omni`; does not install with vLLM 0.34 either. |

For audio inputs, add the multimodal extra. It belongs to `vllm-torchtpu-core`, so a PyPI install names that package:

```bash
# Source checkout (Option 2)
VLLM_TARGET_DEVICE=empty uv pip install -e '.[multimodal]' --group vllm
VLLM_TARGET_DEVICE=empty pip install -e '.[multimodal]' --group vllm \
  --extra-index-url https://download.pytorch.org/whl/cpu

# PyPI (Option 1)
pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  vllm-torchtpu 'vllm-torchtpu-core[multimodal]'
```

Like `torch` and `torchvision`, TorchAudio must come from the PyTorch CPU index, since the default PyPI wheel requires CUDA libraries: `pyproject.toml` routes it there for `uv`, and `pip` needs `--extra-index-url https://download.pytorch.org/whl/cpu`. [TorchAudio 2.11 supports PyTorch 2.11 and newer through its stable ABI](https://github.com/pytorch/audio/blob/4e3e282b0e23a0b9133abc8f719e2fa39be2a6e3/docs/source/installation.rst#compatibility-matrix).

---

## Verify Installation

Verify that vLLM detects the `vllm-torchtpu` platform plugin:

```bash
python -c "from vllm.platforms import current_platform; print(current_platform.device_name)"
```
