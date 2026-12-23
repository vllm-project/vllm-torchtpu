#!/bin/bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -e

usage() {
  cat <<USAGE
Usage: ./docker/build_image.sh [options]

Builds the vllm-torchtpu image from the repository root as the docker context.

Options:
  -t, --image-tag TAG      Tag for the built image (default: vllm-torchtpu-local)
  -s, --vllm-source DIR    Local vLLM source tree to install in editable mode
      --target TARGET      Dockerfile stage to build: prod, dev, or ci (default: prod)
      --vllm-rs            Compile vLLM's Rust frontend (vllm-rs) into the image; takes minutes
      --experimental-rvllm-url LOCATION
                           Include the native Rust serving runtime (rvllm) from
                           LOCATION (https:// or a public gs:// path) holding
                           rvllm and its metadata.json; checked against its sha256
      --label KEY=VALUE    Label to set on the image; repeat for several
      --cache-from SPEC    BuildKit cache import spec; repeat for several
      --cache-to SPEC      BuildKit cache export spec; repeat for several
      --no-cache           Do not use cache when building the image
      --push               Push the built image directly to its registry tag
  -h, --help               Show this help and exit

Examples:
  ./docker/build_image.sh
  ./docker/build_image.sh -t my-vllm-image
  ./docker/build_image.sh -s /path/to/vllm/source

The Dockerfile copies <repo>/vllm into the image. The script stages that
directory itself (a copy of --vllm-source, or an empty directory) and removes it
when it exits. If <repo>/vllm already exists with content, the script refuses
to touch it; pass it with --vllm-source to use it in place.
USAGE
}

# Default values
IMAGE_TAG="vllm-torchtpu-local"
VLLM_SOURCE=""
VLLM_COMMIT_HASH=""
TARGET="prod"
BUILD_VLLM_RS="false"
WITH_EXPERIMENTAL_RVLLM="false"
EXPERIMENTAL_RVLLM_DOWNLOAD_URL=""
LABELS=()
CACHE_FROM=()
CACHE_TO=()
NO_CACHE="false"
PUSH_IMAGE="false"

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -t|--image-tag)
      IMAGE_TAG="$2"
      shift 2
      ;;
    -s|--vllm-source)
      VLLM_SOURCE="$2"
      shift 2
      ;;
    -c|--vllm-commit-hash)
      VLLM_COMMIT_HASH="$2"
      shift 2
      ;;
    --target)
      TARGET="$2"
      shift 2
      ;;
    --vllm-rs)
      BUILD_VLLM_RS="true"
      shift
      ;;
    --experimental-rvllm-url)
      WITH_EXPERIMENTAL_RVLLM="true"
      EXPERIMENTAL_RVLLM_DOWNLOAD_URL="$2"
      shift 2
      ;;
    --label)
      if [[ "${2:-}" != ?*=* ]]; then
        echo "--label expects KEY=VALUE, got: ${2:-}" >&2
        exit 1
      fi
      LABELS+=("$2")
      shift 2
      ;;
    --cache-from)
      if [[ -z "${2:-}" ]]; then
        echo "--cache-from expects a cache spec" >&2
        exit 1
      fi
      CACHE_FROM+=("$2")
      shift 2
      ;;
    --cache-to)
      if [[ -z "${2:-}" ]]; then
        echo "--cache-to expects a cache spec" >&2
        exit 1
      fi
      CACHE_TO+=("$2")
      shift 2
      ;;
    --no-cache)
      NO_CACHE="true"
      shift
      ;;
    --push)
      PUSH_IMAGE="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

echo "===> Building vllm-torchtpu image..."
echo "Image Tag: $IMAGE_TAG"

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../" && pwd)"
STAGED_VLLM="${REPO_ROOT}/vllm"

if [ -n "$VLLM_SOURCE" ] && [ ! -d "$VLLM_SOURCE" ]; then
  echo "vllm source directory not found: $VLLM_SOURCE" >&2
  exit 1
fi

# Enforce VLLM_COMMIT_HASH to prevent silently building from unpinned main
if [ -z "$VLLM_COMMIT_HASH" ]; then
  # Extract the pinned vLLM commit directly from pyproject.toml
  VLLM_COMMIT_HASH="$(sed -nE 's/.*vllm @ git\+https:\/\/github\.com\/vllm-project\/vllm\.git@([a-zA-Z0-9.-]+).*/\1/p' "${REPO_ROOT}/pyproject.toml" | head -n 1)"

  if [ -n "$VLLM_COMMIT_HASH" ]; then
    echo "-c/--vllm-commit-hash not provided. Defaulting to pyproject.toml pin: $VLLM_COMMIT_HASH"
  else
    echo "ERROR: VLLM_COMMIT_HASH could not be parsed from pyproject.toml." >&2
    exit 1
  fi
fi


echo "vLLM Commit Hash: $VLLM_COMMIT_HASH"

# The staged directory is removed only when this script created it. The EXIT
# trap also runs after the INT and TERM handlers, so an interrupted or failed
# docker build leaves nothing behind.
CLEANUP_VLLM=false
cleanup() {
  if [ "$CLEANUP_VLLM" = true ]; then
    echo "===> Cleaning up staged vllm source..."
    rm -rf "${STAGED_VLLM}"
    CLEANUP_VLLM=false
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# The Dockerfile only needs the directory to exist, so the placeholder is an
# empty directory, and an empty directory is the only thing the script reuses.
is_empty_dir() {
  [ -d "$1" ] && [ -z "$(find "$1" -mindepth 1 -print -quit)" ]
}

# Handle local vllm source directory
if [ -n "$VLLM_SOURCE" ] && [ "$(cd "$VLLM_SOURCE" && pwd)" = "${STAGED_VLLM}" ]; then
  echo "===> Using in-tree vllm source at ${STAGED_VLLM} in place..."
elif [ -e "${STAGED_VLLM}" ] && ! is_empty_dir "${STAGED_VLLM}"; then
  echo "Refusing to overwrite existing ${STAGED_VLLM}." >&2
  echo "Move it away, or build from it with: $0 -s ${STAGED_VLLM}" >&2
  exit 1
elif [ -n "$VLLM_SOURCE" ]; then
  echo "===> Copying local vllm source from $VLLM_SOURCE..."
  CLEANUP_VLLM=true
  rm -rf "${STAGED_VLLM}"
  cp -r "$VLLM_SOURCE" "${STAGED_VLLM}"
else
  echo "===> Creating empty vllm directory for build context..."
  CLEANUP_VLLM=true
  mkdir -p "${STAGED_VLLM}"
fi

echo "Build Target: $TARGET"
echo "Compile vllm-rs: $BUILD_VLLM_RS"
echo "Include rvllm: $WITH_EXPERIMENTAL_RVLLM"
echo "No cache: $NO_CACHE"
DOCKER_ARGS=(
  --pull \
  --progress=plain \
  -f "${SCRIPT_DIR}/Dockerfile" \
  -t "${IMAGE_TAG}" \
  --target "${TARGET}" \
  --build-arg VLLM_SOURCE="${VLLM_SOURCE}" \
  --build-arg VLLM_COMMIT_HASH="${VLLM_COMMIT_HASH}" \
  --build-arg BUILD_VLLM_RS="${BUILD_VLLM_RS}" \
  --build-arg WITH_EXPERIMENTAL_RVLLM="${WITH_EXPERIMENTAL_RVLLM}" \
  --build-arg EXPERIMENTAL_RVLLM_DOWNLOAD_URL="${EXPERIMENTAL_RVLLM_DOWNLOAD_URL}" \
)
# A label is image metadata, not a layer: it leaves the layer cache alone.
for LABEL in "${LABELS[@]}"; do
  DOCKER_ARGS+=(--label "${LABEL}")
done
for SPEC in "${CACHE_FROM[@]}"; do
  DOCKER_ARGS+=(--cache-from "${SPEC}")
done
for SPEC in "${CACHE_TO[@]}"; do
  DOCKER_ARGS+=(--cache-to "${SPEC}")
done
if [ "${NO_CACHE}" = "true" ]; then
  DOCKER_ARGS+=(--no-cache)
fi
if [ "${PUSH_IMAGE}" = "true" ]; then
  DOCKER_ARGS+=(--push)
fi

# Run docker build
DOCKER_BUILDKIT=1 docker build "${DOCKER_ARGS[@]}" "${REPO_ROOT}"

cleanup
echo "===> Done!"
