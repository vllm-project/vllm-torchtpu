# Docker images

This folder contains the Dockerfile used to build the main image variants for vllm-torchtpu.

## Pre-built Images on Docker Hub

Official pre-built `vllm-torchtpu` Docker images are publicly available on Docker Hub at [`vllm/vllm-torchtpu`](https://hub.docker.com/r/vllm/vllm-torchtpu/tags). No registry authentication is required.

| Docker Hub Tag | Dockerfile Stage | Installed Dependencies | Intended Use |
| :--- | :--- | :--- | :--- |
| `vllm/vllm-torchtpu:latest`<br>`vllm/vllm-torchtpu:vX.Y.Z` | `--target prod` | Runtime only (`--group vllm --extra multimodal` + `vllm-torchtpu`) | Production serving and inference |
| `vllm/vllm-torchtpu:nightly`<br>`vllm/vllm-torchtpu:nightly-YYYYMMDD-<commit>-<vllm>` | `--target dev` | Runtime + test & benchmark tools (`--group vllm --extra multimodal --group test --extra benchmarking`, editable install) | Local development, running `pytest`, type checking, and benchmarking |

> [!NOTE]
> Release images (`:latest`, `:vX.Y.Z`) are built from `--target prod` and do **not** include test or benchmarking dependencies. For development, testing, or running `tools/typecheck_full.sh`, use `vllm/vllm-torchtpu:nightly` (`--target dev`). The intermediate `--target ci` base stage (which does not install `vllm-torchtpu` itself) is not published to Docker Hub; build it locally with `./docker/build_image.sh --target ci` if needed.

### Release Images (`--target prod`)

Release images are built from the `--target prod` Dockerfile stage and contain a standard runtime installation of `vllm` and `vllm-torchtpu`.

* **Latest Stable Release** (`:latest`):

  ```bash
  docker pull vllm/vllm-torchtpu:latest
  ```

* **Pinned Version Release** (`:vX.Y.Z`, e.g., `v0.32.0`):

  ```bash
  docker pull vllm/vllm-torchtpu:v0.32.0
  ```

### Nightly Images (`--target dev`)

Nightly images are built automatically every night from the `main` branch (`--target dev` stage, which includes the repository source, `--group test` dependencies, and `--extra benchmarking` tools):

* **Latest Nightly Build** (`:nightly`):

  ```bash
  docker pull vllm/vllm-torchtpu:nightly
  ```

* **Date- and Commit-Pinned Nightly Tags** (`:nightly-YYYYMMDD-<commit>-<vllm-version>`):

  ```bash
  docker pull vllm/vllm-torchtpu:nightly-20261029-1689a6b-v0.32.0
  ```

The moving `:nightly` tag names no commit. Each image records the commit it was built from in its `org.opencontainers.image.revision` label, which you can read without pulling the image. An image built before the label was added, which includes tags published earlier and releases from branches cut earlier, prints nothing:

```bash
docker buildx imagetools inspect vllm/vllm-torchtpu:nightly \
  --format '{{ index .Image.Config.Labels "org.opencontainers.image.revision" }}'
```

Browse all available release and nightly tags at [`https://hub.docker.com/r/vllm/vllm-torchtpu/tags`](https://hub.docker.com/r/vllm/vllm-torchtpu/tags).

### Running the Container on a Cloud TPU VM

Include `--privileged`, `--net=host`, and `--shm-size 150gb` so the container can access the `/dev/vfio/*` TPU devices and shared host memory:

```bash
sudo docker run -it --rm \
  --name $USER-vllm \
  --privileged \
  --net=host \
  -v /dev/shm:/dev/shm \
  --shm-size 150gb \
  -p 8000:8000 \
  --entrypoint /bin/bash \
  vllm/vllm-torchtpu:latest
```

## Image targets

### `ci:latest`
CI image target built from `--target ci`.

Use this image for CI and test infrastructure. It includes extra tooling on top of the base runtime, such as:

* C/C++ build toolchain (`build-essential`, `cmake`, `ninja-build`) and `git`
* `openssh-client` (for SSH git remotes) and `less`
* `google-cloud-cli`
* `gcsfuse`
* `lsof` and `psmisc` (`fuser`)

> [!NOTE]
> This image does not install the `vllm-torchtpu` project itself, only the dependencies and tools needed for CI.

Example build using the standard helper script:

```bash
./docker/build_image.sh --target ci -t ci:latest
```

### `dev:latest`
Developer image target built from `--target dev`.

This image is based on the `ci` variant, copies the repository into the image, and installs the project in editable mode with the `vllm`/`test` dependency groups and the `multimodal` and `benchmarking` extras:

* dependencies: `--group vllm --extra multimodal --group test --extra benchmarking`
* intended for local development, debugging, and running tests

Example build using the standard helper script:

```bash
./docker/build_image.sh --target dev -t dev:latest
```

### `prod:latest`
Production image target built from `--target prod`.

This image is intended for regular runtime usage. It builds directly on the minimal runtime `base` stage (which retains `procps` for `ps`/`top`/`free` pod debugging), performs a standard install of the project, and omits `git`, `openssh-client`, `less`, C/C++ build tools (`build-essential`, `cmake`, `ninja-build`), `psmisc`, `lsof`, `google-cloud-cli`, and `gcsfuse`. Use `--target dev` (or `:nightly`) if you need compilers, `git`, or additional debugging and process utilities.

Example build using the standard helper script:

```bash
./docker/build_image.sh --target prod -t prod:latest
```

## vllm-router

The `ci` and `dev` targets carry [vllm-router](https://github.com/vllm-project/router) at `/usr/local/bin/vllm-router`, built from the commit in the `VLLM_ROUTER_COMMIT` build arg. The disaggregated benchmark clients start it in prefill/decode mode: `disagg_benchmark.sh` always does for the Qwen3.5 1P1D pair, and `k3_agentx_client_pod.sh` does when a serve config sets `AGENTX_PROXY=router`, otherwise using the toy proxy in `examples/disagg`.

## vllm-rs and numactl

Every target has `numactl`, which `--numa-bind` uses to launch each worker.

vLLM's Rust frontend, `vllm-rs`, is compiled into the image only with `--vllm-rs` (build arg `BUILD_VLLM_RS=true`), since the compile takes minutes. It is built from the vLLM commit the image installs, sits at `/usr/local/bin/vllm-rs`, and is linked inside the `vllm` package, where vLLM looks for it by default, so `VLLM_USE_RUST_FRONTEND=1` alone makes `vllm serve` use it:

```bash
./docker/build_image.sh --target dev --vllm-rs -t dev:latest
```

An image built with `--vllm-source` drops it, as the binary matches the pinned vLLM rather than the source tree.

## Useful build arguments

The Dockerfile also supports a few build arguments that may be useful in advanced workflows:

* `VLLM_SOURCE`: when set, installs `vllm` from the copied local source tree

Example using the helper script with build arguments:

```bash
./docker/build_image.sh \
  --target prod \
  -t prod:latest
```
