# Dockerfile for vllm-torchtpu.
# This Dockerfile builds images for running vLLM on Google Cloud TPUs.
# It pre-installs all dependencies from pyproject.toml (including torch-tpu) in the base variant.

# Whether to compile vllm-rs, vLLM's Rust frontend, into the images
# (docker/build_image.sh --vllm-rs). See the vllm-rs stages below. Declared
# before the first FROM so that a FROM line can read it.
ARG BUILD_VLLM_RS=false

# Whether to include rvllm, the native Rust serving runtime, in the images
# (docker/build_image.sh --experimental-rvllm-url URL). Declared before the
# first FROM so that a FROM line can read it.
ARG WITH_EXPERIMENTAL_RVLLM=false
ARG EXPERIMENTAL_RVLLM_DOWNLOAD_URL=""

# Build toolchain shared by deps-builder (for compiling Python dependencies into
# base) and ci/dev (for test/benchmarking/omni extras and editable installs).
# Declared once before the first FROM so both stages stay in sync.
ARG BUILD_TOOLCHAIN_PKGS="build-essential cmake git ninja-build"

# vllm-router (vllm-project/router), the prefill/decode router the
# disaggregated benchmarks put in front of an engine pair. Built from source
# in a stage of its own; the pin is a build arg so a run can try another
# commit without touching this file.
FROM python:3.12-slim-trixie AS router-build

# pkg-config and libssl-dev: hf-hub links the system OpenSSL.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get upgrade -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      curl git build-essential pkg-config libssl-dev && \
    rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.95

ARG VLLM_ROUTER_COMMIT=5d3c3af9a41dec2d5ecff412024b7a743763472d
WORKDIR /build/router
RUN git clone --quiet --filter=blob:none https://github.com/vllm-project/router.git . && \
    git checkout --quiet "${VLLM_ROUTER_COMMIT}"

# The soft open-file limit of a BuildKit RUN step (1024) is too low for one
# rustc per core.
RUN --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/opt/cargo/git \
    ulimit -n "$(ulimit -Hn)" && \
    cargo build --release --locked --bin vllm-router && \
    install -m 0755 target/release/vllm-router /usr/local/bin/vllm-router && \
    vllm-router --version

# vllm-rs, vLLM's Rust frontend, compiled from the vLLM commit the image
# installs when BUILD_VLLM_RS=true. Off by default: the compile takes minutes,
# and only runs that set VLLM_USE_RUST_FRONTEND=1 use the binary. vLLM's own
# install builds it only when cargo is present, so it gets a stage of its own,
# which keeps the toolchain out of the images.
FROM python:3.12-slim-trixie AS vllm-rs-true

# perl (slim has only perl-base) for the vendored OpenSSL build.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get upgrade -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      curl git build-essential perl && \
    rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none

# Only vLLM's Rust sources, at the commit build_image.sh passes (the
# pyproject.toml pin unless overridden), and the toolchain vLLM pins there.
ARG VLLM_COMMIT_HASH
WORKDIR /build/vllm
RUN test -n "${VLLM_COMMIT_HASH}" || { echo "VLLM_COMMIT_HASH is required to build vllm-rs; build with docker/build_image.sh" >&2; exit 1; } && \
    git clone --quiet --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git . && \
    git sparse-checkout set rust && \
    git checkout --quiet "${VLLM_COMMIT_HASH}" && \
    rustup toolchain install --profile minimal "$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml)"

# The cargo build vLLM's setuptools-rust step runs (tools/build_rust.py),
# with the version it would stamp. The soft open-file limit of a BuildKit RUN
# step (1024) is too low for one rustc per core.
RUN --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/opt/cargo/git \
    ulimit -n "$(ulimit -Hn)" && \
    version="$(git describe --tags --exact-match 2>/dev/null || git rev-parse --short HEAD)" && \
    VLLM_RS_BUILD_VERSION="${version#v}" CARGO_TARGET_DIR=/build/target \
    cargo build --release --locked --manifest-path rust/src/cmd/Cargo.toml --bin vllm-rs --features native-tls-vendored && \
    install -D -m 0755 /build/target/release/vllm-rs /out/vllm-rs && \
    /out/vllm-rs --version

# BUILD_VLLM_RS=false: no vllm-rs.
FROM python:3.12-slim-trixie AS vllm-rs-false
WORKDIR /out

# The flag picks one of the two; BuildKit builds only the stage picked.
FROM vllm-rs-${BUILD_VLLM_RS} AS vllm-rs

# rvllm, the native Rust serving runtime, included when WITH_EXPERIMENTAL_RVLLM=true.
# Off by default. EXPERIMENTAL_RVLLM_DOWNLOAD_URL is a location holding `rvllm`
# and its `metadata.json`, the same as the launcher's --rvllm-binary location
# (src/vllm_torchtpu/experimental/rust/README.md). The binary is checked against
# the sha256 in metadata.json and run once.
FROM python:3.12-slim-trixie AS rvllm-true

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get upgrade -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

ARG EXPERIMENTAL_RVLLM_DOWNLOAD_URL
WORKDIR /out
# TODO: support private gs:// buckets; a gs:// location is fetched over public
# HTTPS.
RUN set -e; \
    url="${EXPERIMENTAL_RVLLM_DOWNLOAD_URL%/}"; \
    case "${url}" in \
      https://*) ;; \
      gs://*) url="https://storage.googleapis.com/${url#gs://}" ;; \
      "") echo "EXPERIMENTAL_RVLLM_DOWNLOAD_URL must be set when WITH_EXPERIMENTAL_RVLLM=true" >&2; exit 1 ;; \
      *) echo "EXPERIMENTAL_RVLLM_DOWNLOAD_URL must be https:// or gs://: ${url}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "${url}/metadata.json" -o /tmp/rvllm-metadata.json; \
    curl -fsSL "${url}/rvllm" -o /out/rvllm; \
    sha="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha256"])' /tmp/rvllm-metadata.json)"; \
    echo "${sha}  /out/rvllm" | sha256sum -c -; \
    rm /tmp/rvllm-metadata.json; \
    chmod 0755 /out/rvllm; \
    /out/rvllm --version

# WITH_EXPERIMENTAL_RVLLM=false: no rvllm binary.
FROM python:3.12-slim-trixie AS rvllm-false
WORKDIR /out

# The flag picks one of the two; BuildKit builds only the stage picked.
FROM rvllm-${WITH_EXPERIMENTAL_RVLLM} AS rvllm

# Dependency builder stage: installs git and the C/C++ build toolchain to
# resolve and compile Python dependencies from pyproject.toml. Keeping the
# build toolchain in this stage avoids shipping compilers, headers, or git in
# the runtime base and prod images.
#
# Python 3.12 is a hard constraint, not a preference: tpu-raiden-torch publishes
# cp312 wheels only. Moving off it needs raiden to ship the newer ABI first.
FROM python:3.12-slim-trixie AS deps-builder

ARG BUILD_TOOLCHAIN_PKGS
# git so uv can clone the vllm source dependency, and the toolchain for
# packages that build from source.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get upgrade -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ${BUILD_TOOLCHAIN_PKGS} && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /workspace/vllm-torchtpu

# Copy pyproject.toml to extract dependencies and read settings
COPY pyproject.toml .

# If VLLM_COMMIT_HASH is passed (e.g., testing upstream HEAD in CI),
# dynamically update pyproject.toml inside the container before building.
ARG VLLM_COMMIT_HASH
RUN if [ -n "$VLLM_COMMIT_HASH" ]; then \
      sed -i -E "s|(git\+https://github\.com/vllm-project/vllm\.git@)[a-zA-Z0-9.-]+|\1${VLLM_COMMIT_HASH}|g" pyproject.toml; \
    fi

# Note: we **intentionally** set VLLM_TARGET_DEVICE="empty", see README.
ENV CXX=g++
ENV CC=gcc
ENV VLLM_TARGET_DEVICE=empty
ENV UV_TORCH_BACKEND=cpu

# Install all dependencies from pyproject.toml.
# vLLM comes from the `vllm` dependency group (see pyproject.toml).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
      -r pyproject.toml \
      --group vllm \
      --extra multimodal

# Variant 1: The Runtime (Base Image with pre-installed dependencies)
# This variant provides the core runtime environment with all external dependencies
# (including torch-tpu) pre-installed, without build-time toolchains.
FROM python:3.12-slim-trixie AS base

# curl for health checks, libgoogle-perftools4t64 for the tcmalloc allocator
# enabled below, libgomp1 for OpenMP runtime support in compiled Python wheels,
# numactl for vLLM's --numa-bind, which launches each worker under it,
# procps (ps, free, top) for basic serving pod debugging, and
# libibverbs1 + ibverbs-providers for the tpu-sync-torch extension's Peregrine
# RDMA transport (libibverbs1 is linked at import even without RDMA;
# ibverbs-providers supplies the user-space provider drivers loaded via dlopen
# that --no-install-recommends otherwise omits).
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get upgrade -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      curl \
      ibverbs-providers \
      libgoogle-perftools4t64 \
      libgomp1 \
      libibverbs1 \
      numactl \
      procps && \
    rm -rf /var/lib/apt/lists/*

# tcmalloc for every derived image. Set after the install above, so that
# intermediate steps do not fail preloading a library that is not there yet.
# Symlink to an arch-agnostic, root-owned absolute path so both x86_64 and
# aarch64 work without bare-soname LD_PRELOAD search-path hijacking.
RUN LIB="/usr/lib/$(uname -m)-linux-gnu/libtcmalloc.so.4" && \
    test -f "$LIB" && \
    ln -sf "$LIB" /usr/local/lib/libtcmalloc.so.4
ENV LD_PRELOAD=/usr/local/lib/libtcmalloc.so.4

# The interpreter lives in /usr/local, so Debian's usual /usr/bin/python3 does
# not exist. Nothing in this repo needs it, but third-party tooling run inside
# the image may assume the Debian path.
RUN ln -sf "$(command -v python)" /usr/bin/python3

WORKDIR /workspace/vllm-torchtpu

# Note: we **intentionally** set VLLM_TARGET_DEVICE="empty", see README.
ENV VLLM_TARGET_DEVICE=empty
ENV UV_TORCH_BACKEND=cpu

COPY --from=deps-builder /usr/local /usr/local
COPY --from=deps-builder /workspace/vllm-torchtpu/pyproject.toml .

# The Rust frontend, with BUILD_VLLM_RS=true: on PATH, and inside the vllm
# package, where vLLM's build would install it and where
# VLLM_RUST_FRONTEND_PATH=auto (the default) looks, so VLLM_USE_RUST_FRONTEND=1
# alone selects it. The path is not set here: vLLM warns about it whenever it
# reads its env vars without the frontend enabled.
COPY --from=vllm-rs /out/ /usr/local/bin/
RUN if [ -e /usr/local/bin/vllm-rs ]; then \
      pkg="$(python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))')" && \
      test -d "$pkg" && \
      ln -s /usr/local/bin/vllm-rs "$pkg/vllm-rs"; \
    fi

# The native Rust serving runtime (rvllm), with WITH_EXPERIMENTAL_RVLLM=true: on PATH.
COPY --from=rvllm /out/ /usr/local/bin/

# Verify that LD_PRELOAD resolves and core third-party runtime modules import
# cleanly in the minimal base image (before ci/dev/omni install additional
# system packages), so every build catches missing runtime libraries before
# prod is published. One interpreter imports all of them, so that a conflict
# between their native libraries also fails the build.
RUN test -e "$LD_PRELOAD" && \
    if [ "$(uname -m)" = "x86_64" ]; then TPU_SYNC="tpu_sync,"; fi && \
    PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -c \
    "import av, cv2, jax, numba, PIL, ray, scipy, soundfile, torch, torchaudio, torchvision, ${TPU_SYNC} transformers, vllm"


# Variant 2: The CI Environment (CI/CD Variant)
# This variant builds on top of the runtime base, installing additional packages
# and testing tools needed for CI/CD pipelines.
FROM base AS ci

# Copy bktec binary from Buildkite Test Engine client image
COPY --from=buildkite/test-engine-client /usr/local/bin/bktec /usr/local/bin/bktec

# The agent CLI, so a pod can upload its own results before it is deleted.
COPY --from=buildkite/agent:3 /usr/local/bin/buildkite-agent /usr/local/bin/buildkite-agent

ARG BUILD_TOOLCHAIN_PKGS
# Install tools needed for CI and dev (build toolchain, gcloud, gcsfuse, less, lsof, openssh-client, psmisc)
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ${BUILD_TOOLCHAIN_PKGS} \
      apt-transport-https \
      ca-certificates \
      gnupg \
      less \
      lsof \
      lsb-release \
      openssh-client \
      psmisc && \
    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg && \
    echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | tee -a /etc/apt/sources.list.d/google-cloud-sdk.list && \
    echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt gcsfuse-$(lsb_release -c -s) main" | tee -a /etc/apt/sources.list.d/gcsfuse.list && \
    apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      gcsfuse \
      google-cloud-cli && \
    rm -rf /var/lib/apt/lists/*

ENV CXX=g++
ENV CC=gcc

# The P/D router the disaggregated benchmark clients start when the serve
# config asks for it (AGENTX_PROXY=router). A client-side tool, so ci and
# dev only; prod serves and does not route.
COPY --from=router-build /usr/local/bin/vllm-router /usr/local/bin/vllm-router

# Start from an empty PYTHONPATH; the dev and prod stages set their own.
ENV PYTHONPATH=""

WORKDIR /workspace/vllm-torchtpu

# Mark mounted directory as safe for git and maintain backward compatibility
RUN git config --global --add safe.directory /workspace/vllm-torchtpu && \
    git config --global --add safe.directory /root/torchtpu-vllm && \
    mkdir -p /root /workspace && \
    ln -sfnT /workspace/vllm-torchtpu /root/torchtpu-vllm && \
    ln -sfnT /workspace/vllm-torchtpu /workspace/torchtpu-vllm

# Variant 3: Developer Image (Dev Variant with test/benchmark tools)
# This variant contains all source code and is intended for active development.
# It installs testing and benchmarking tools in editable mode.
FROM ci AS dev

# Pre-install test and benchmarking dependencies before copying full source tree
# so that changes to folders like src/ or tests/ do not invalidate the
# dependency installation layer cache.
# --group vllm and --extra multimodal keep base's packages in this resolution,
# so the test/benchmarking deps cannot move them outside their pins.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
      -r pyproject.toml \
      --group vllm \
      --group test \
      --extra benchmarking \
      --extra multimodal

COPY . .

# If VLLM_COMMIT_HASH is passed (e.g., testing upstream HEAD in CI),
# dynamically update pyproject.toml inside the container after COPY . .
# so changes made during the base stage are not overwritten.
ARG VLLM_COMMIT_HASH
RUN if [ -n "$VLLM_COMMIT_HASH" ]; then \
      sed -i -E "s|(git\+https://github\.com/vllm-project/vllm\.git@)[a-zA-Z0-9.-]+|\1${VLLM_COMMIT_HASH}|g" pyproject.toml; \
    fi

# Scoped to the vllm-torchtpu-core dist: the unscoped SETUPTOOLS_SCM_PRETEND_VERSION
# also applies to any other scm-versioned package built in this step.
RUN --mount=type=cache,target=/root/.cache/uv \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_TORCHTPU_CORE=0.0.0 \
    uv pip install --system --no-deps -e .

# Install vLLM from source if requested.
# If VLLM_SOURCE is provided, we build it in editable mode.
ARG VLLM_SOURCE
# Copy vllm source (might be empty if not provided)
COPY vllm /workspace/vllm-torchtpu/vllm

# Install vllm from source if requested, otherwise clean up dummy dir. A source
# install first drops a vllm-rs from the base stage and its link in the
# installed vllm package: the binary matches the pinned vLLM, not this tree,
# and the link would keep the old package directory from being removed.
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$VLLM_SOURCE" ]; then \
      pkg="$(python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))')" && \
      rm -f /usr/local/bin/vllm-rs "$pkg/vllm-rs" && \
      uv pip install --system --no-deps \
        -e /workspace/vllm-torchtpu/vllm ; \
    else \
      rm -rf /workspace/vllm-torchtpu/vllm ; \
    fi

ENV PYTHONPATH="/workspace/vllm-torchtpu/src:/workspace/vllm-torchtpu"
CMD ["/bin/bash"]


# Variant 4: Omni Image (Omni Variant with dev + omni dependencies)
FROM dev AS omni

# vllm-omni depends on opencv-python (not -headless), whose cv2 links libGL and
# glib; without them multi-rank diffusion workers crash at startup.
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0t64 && \
    rm -rf /var/lib/apt/lists/*

# --group vllm keeps vLLM's source pin in this resolution, so vllm-omni cannot
# replace it with a PyPI vllm. --group omni-git supplies the omni extra's
# vllm-omni from its git tag until the release is on PyPI (see pyproject.toml).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
      -r pyproject.toml \
      --group vllm \
      --extra omni \
      --group omni-git


# Variant 5: Production/Full Image (Production/Minimal Variant)
# This variant copies all source code and installs the package regularly
# without extra dev/testing tools, starting directly from the runtime base.
FROM base AS prod
WORKDIR /workspace/vllm-torchtpu
COPY . .

# If VLLM_COMMIT_HASH is passed (e.g., testing upstream HEAD in CI),
# dynamically update pyproject.toml inside the container after COPY . .
# so changes made during the base stage are not overwritten.
ARG VLLM_COMMIT_HASH
RUN if [ -n "$VLLM_COMMIT_HASH" ]; then \
      sed -i -E "s|(git\+https://github\.com/vllm-project/vllm\.git@)[a-zA-Z0-9.-]+|\1${VLLM_COMMIT_HASH}|g" pyproject.toml; \
    fi

# Use --no-deps to preserve layer caching since dependencies were already resolved and installed in base.
RUN --mount=type=cache,target=/root/.cache/uv \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_TORCHTPU_CORE=0.0.0 \
    uv pip install --system --no-deps .

RUN if [ -z "$VLLM_SOURCE" ] && [ -d /workspace/vllm-torchtpu/vllm ]; then \
      rm -rf /workspace/vllm-torchtpu/vllm ; \
    fi

RUN mkdir -p /root /workspace && \
    ln -sfnT /workspace/vllm-torchtpu /root/torchtpu-vllm && \
    ln -sfnT /workspace/vllm-torchtpu /workspace/torchtpu-vllm
ENV PYTHONPATH="/workspace/vllm-torchtpu/src:/workspace/vllm-torchtpu"
CMD ["/bin/bash"]
