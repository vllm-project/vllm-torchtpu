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

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../release/lib.sh" # RELEASE_BRANCH_REGEX, RELEASE_TAG_REGEX, image_revision_label, registry_digest
echo "--- Cleaning up old Docker images and cache"
bash "${SCRIPT_DIR}/cleanup_docker.sh"

TARGET="${1:-dev}"
case "${TARGET}" in
  dev)
    IMAGE_SUFFIX=""
    ;;
  prod)
    IMAGE_SUFFIX="-${TARGET}"
    ;;
  *)
    echo "[FATAL] Unsupported target '${TARGET}'; expected dev or prod." >&2
    exit 1
    ;;
esac

IMAGE_REPO="us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu-ci/vllm-torchtpu"
COMMIT_HASH="${BUILDKITE_COMMIT:-latest}"
# Resolve the target vLLM commit SHA from build metadata
VLLM_COMMIT_HASH="$(buildkite-agent meta-data get "VLLM_COMMIT_HASH" --default "")"
if [ -z "${VLLM_COMMIT_HASH}" ]; then
  echo "[FATAL] VLLM_COMMIT_HASH metadata is empty; bootstrap.sh did not set it." >&2
  exit 1
fi

BASE_TAG="${COMMIT_HASH}-${VLLM_COMMIT_HASH}${IMAGE_SUFFIX}"
BASE_IMAGE_TAG="${IMAGE_REPO}:${BASE_TAG}"
BUILD_LABEL_ARGS=()
if [[ "${COMMIT_HASH}" =~ ^[0-9a-f]{40}$ ]]; then
  BUILD_LABEL_ARGS+=(--label "$(image_revision_label "${COMMIT_HASH}")")
fi

# CI_IMAGE replaces the dev image outright, so it would silently drop the
# wheel layering that BASE_IMAGE_OVERRIDE (below) asks for.
if [[ -n "${CI_IMAGE:-}" && -n "${BASE_IMAGE_OVERRIDE:-}" ]]; then
  echo "[FATAL] Set CI_IMAGE or BASE_IMAGE_OVERRIDE, not both." >&2
  exit 1
fi

# CI_IMAGE=<image> (the dev target only): publish that image as this build's
# and build nothing, as K3_ENGINE_IMAGE does for the Kimi-K3 engine image. The
# image's code is what the steps run, so give one built from a commit whose
# image would be the same - a rerun of a pipeline-only change, say.
if [[ -n "${CI_IMAGE:-}" && -z "${IMAGE_SUFFIX}" ]]; then
  if ! docker manifest inspect "${CI_IMAGE}" >/dev/null 2>&1; then
    echo "[FATAL] CI_IMAGE=${CI_IMAGE} is not in the registry." >&2
    exit 1
  fi
  echo "--- Image given: ${CI_IMAGE}"
  buildkite-agent meta-data set "CI_IMAGE_TAG" "${CI_IMAGE}"
  echo "--- Done setup_docker_env.sh"
  exit 0
fi

# CI_IMAGE_PROD=<image> (the prod target only): the same for the prod image, so
# a build qualifies that exact prod image (vllm-torchtpu-nightly passes the
# candidate prod digest it promotes) rather than building its own.
if [[ -n "${CI_IMAGE_PROD:-}" && "${TARGET}" == "prod" ]]; then
  if ! docker manifest inspect "${CI_IMAGE_PROD}" >/dev/null 2>&1; then
    echo "[FATAL] CI_IMAGE_PROD=${CI_IMAGE_PROD} is not in the registry." >&2
    exit 1
  fi
  echo "--- Image given: ${CI_IMAGE_PROD}"
  buildkite-agent meta-data set "CI_IMAGE_TAG-prod" "${CI_IMAGE_PROD}"
  echo "--- Done setup_docker_env.sh"
  exit 0
fi

# A single-leg build accepts at most one wheel version override.
if [[ -n "${TORCH_TPU_VERSION_OVERRIDE:-}" && -n "${TPU_SYNC_TORCH_VERSION_OVERRIDE:-}" ]]; then
  echo "[FATAL] Both TORCH_TPU_VERSION_OVERRIDE and TPU_SYNC_TORCH_VERSION_OVERRIDE are set; set only one version override per build." >&2
  exit 1
fi

# bootstrap.py (and bootstrap_dev.sh) resolves, normalizes, and validates the
# canary leg once and publishes only 'torch-tpu' or 'tpu-sync' to meta-data.
CANARY_LEG="$(buildkite-agent meta-data get "TORCHTPU_NIGHTLY_LEG" --default "")"
if [ -z "${CANARY_LEG}" ]; then
  if [[ -n "${TORCH_TPU_VERSION_OVERRIDE:-}" || -n "${TPU_SYNC_TORCH_VERSION_OVERRIDE:-}" ]]; then
    echo "[FATAL] Wheel version override is set without TORCHTPU_NIGHTLY_LEG metadata; run via bootstrap.py." >&2
    exit 1
  fi
fi

# BASE_IMAGE_OVERRIDE (below) is the base a canary leg layers its wheel over;
# without a leg there is nothing to layer, so it would silently test this
# commit's own image instead.
if [[ -n "${BASE_IMAGE_OVERRIDE:-}" && -z "${CANARY_LEG}" ]]; then
  echo "[FATAL] BASE_IMAGE_OVERRIDE is set, but this is not a torch-tpu or tpu-sync canary build." >&2
  exit 1
fi

# The base image (below) has the vLLM pinned in pyproject.toml at its commit,
# which (the commits matching) is this checkout's pin. A build asking for
# another vLLM (VLLM_COMMIT_HASH_OVERRIDE) would test the pinned one, and the
# wheel build and the verified-commit report would credit it to the other.
# Checked on every target, so a -prod build stops here too.
if [[ -n "${BASE_IMAGE_OVERRIDE:-}" ]]; then
  PINNED_VLLM="$(python3 "${SCRIPT_DIR}/bootstrap.py" vllm-pin)" || {
    echo "[FATAL] Could not read the pinned vLLM from pyproject.toml." >&2
    exit 1
  }
  if [[ "${VLLM_COMMIT_HASH}" != "${PINNED_VLLM}" ]]; then
    echo "[FATAL] BASE_IMAGE_OVERRIDE ${BASE_IMAGE_OVERRIDE} has the pinned vLLM ${PINNED_VLLM}, but this build asks for vLLM ${VLLM_COMMIT_HASH}. Drop VLLM_COMMIT_HASH_OVERRIDE or BASE_IMAGE_OVERRIDE." >&2
    exit 1
  fi
fi

# bootstrap.py resolves build eligibility once and publishes 'main' to
# CI_IMAGE_MARKER_PREFIX meta-data.
MARKER_PREFIX="$(buildkite-agent meta-data get "CI_IMAGE_MARKER_PREFIX" --default "")"

# Verify COMMIT_HASH is an ancestor of refs/remotes/origin/main when the
# checkout has that ref. On shallow checkouts, deepen in the same steps as
# _PR_FETCH_DEPTHS in .buildkite/scripts/bootstrap.py before skipping.
is_origin_main_ancestor() {
  if [[ ! -e .git ]] || ! command -v git >/dev/null 2>&1 \
      || ! git rev-parse --verify --quiet 'refs/remotes/origin/main^{commit}' >/dev/null 2>&1; then
    return 0
  fi
  if git merge-base --is-ancestor -- "${COMMIT_HASH}" refs/remotes/origin/main >/dev/null 2>&1; then
    return 0
  fi
  if git remote get-url origin >/dev/null 2>&1; then
    if [[ "$(git rev-parse --is-shallow-repository 2>/dev/null || echo false)" == "true" ]]; then
      local depth
      for depth in 20 200 1000; do
        git fetch --quiet "--depth=${depth}" origin +refs/heads/main:refs/remotes/origin/main >/dev/null 2>&1 || true
        if git merge-base --is-ancestor -- "${COMMIT_HASH}" refs/remotes/origin/main >/dev/null 2>&1; then
          return 0
        fi
        if [[ "$(git rev-parse --is-shallow-repository 2>/dev/null || echo false)" != "true" ]]; then
          break
        fi
      done
    else
      git fetch --quiet origin +refs/heads/main:refs/remotes/origin/main >/dev/null 2>&1 || true
      if git merge-base --is-ancestor -- "${COMMIT_HASH}" refs/remotes/origin/main >/dev/null 2>&1; then
        return 0
      fi
    fi
  fi
  echo "WARNING: Commit ${COMMIT_HASH} is not an ancestor of origin/main; skipping main marker tag." >&2
  return 1
}

publish_ci_marker_tag() {
  if [[ -z "${MARKER_PREFIX}" ]]; then
    return 0
  fi
  if [[ -n "${CI_IMAGE:-}" || -n "${CANARY_LEG}" ]]; then
    return 0
  fi
  # Require a full 40-char lowercase hex SHA matching line 50's revision label
  # so every marker tag names an image whose revision label verifies the commit.
  if [[ ! "${COMMIT_HASH}" =~ ^[0-9a-f]{40}$ ]]; then
    return 0
  fi
  if [[ "${MARKER_PREFIX}" != "main" ]]; then
    echo "WARNING: Ignoring invalid CI_IMAGE_MARKER_PREFIX '${MARKER_PREFIX}'." >&2
    return 0
  fi
  is_origin_main_ancestor || return 0

  local marker_tag="${IMAGE_REPO}:${MARKER_PREFIX}-${BASE_TAG}"
  if [[ "${CI_IMAGE_REBUILD:-0}" != "1" ]] \
      && docker buildx imagetools inspect "${marker_tag}" >/dev/null 2>&1; then
    echo "--- Immutable CI marker tag ${marker_tag} already exists; skipping re-tag"
    return 0
  fi
  echo "--- Publishing immutable CI marker tag: ${marker_tag}"
  # --prefer-index=false copies the manifest as-is so the marker tag resolves
  # to the exact same digest as BASE_IMAGE_TAG without wrapping a new index.
  # Tag publication is advisory so transient registry errors never break CI.
  if ! docker buildx imagetools create --prefer-index=false \
      -t "${marker_tag}" \
      "${BASE_IMAGE_TAG}"; then
    echo "WARNING: Failed to publish CI marker tag ${marker_tag}; continuing build." >&2
  fi
}

# Nightly and release builds bypass BuildKit layer cache (and, for non-canary
# builds, registry image reuse) so published/gated builds pick up fresh
# upstream base/package updates, while PR, merge-queue, and post-merge main
# builds reuse the retained local and registry BuildKit cache. Canary builds
# intentionally pull a prebuilt base image when available to isolate the wheel
# delta, passing --no-cache only when building the base image from scratch.
# RELEASE_BRANCH_REGEX and RELEASE_TAG_REGEX come from release/lib.sh.
USE_NO_CACHE=false
IS_PR_OR_MQ=false
if [[ "${BUILDKITE_PULL_REQUEST:-false}" != "false" || -n "${BUILDKITE_MERGE_QUEUE_BASE_BRANCH:-}" ]]; then
  IS_PR_OR_MQ=true
fi
if [[ "${NIGHTLY:-0}" == "1" ]]; then
  USE_NO_CACHE=true
elif [[ "${IS_PR_OR_MQ}" == false ]] && {
  [[ "${BUILDKITE_BRANCH:-}" =~ ${RELEASE_BRANCH_REGEX} ]] \
    || [[ "${BUILDKITE_TAG:-}" =~ ${RELEASE_TAG_REGEX} ]]
}; then
  USE_NO_CACHE=true
fi

# A rerun of a commit - a retried build, or a second build of the same commit -
# finds its image in the registry already: publish it and skip the build, as
# build_k3_engine_image.sh does for the engine image. The tag names this commit
# and the vLLM ref the image is built from, and the steps pull it by that tag
# either way. Skipping also keeps the rerun off the builder's disk and off the
# package registries, either of which can fail a build with nothing new to
# build. CI_IMAGE_REBUILD=1 builds anyway. Non-canary nightly and release
# builds (USE_NO_CACHE=true) always rebuild fresh instead of reusing a cached
# PR/main image, and the nightly canary below layers fresh wheels over the base
# image.
if [[ -z "${CANARY_LEG}" && "${CI_IMAGE_REBUILD:-0}" != "1" && "${USE_NO_CACHE}" == false ]] \
    && docker manifest inspect "${BASE_IMAGE_TAG}" >/dev/null 2>&1; then
  echo "--- ${BASE_IMAGE_TAG} is already in the registry; reusing it"
  publish_ci_marker_tag
  buildkite-agent meta-data set "CI_IMAGE_TAG${IMAGE_SUFFIX}" "${BASE_IMAGE_TAG}"
  echo "--- Done setup_docker_env.sh"
  exit 0
fi

# Shared BuildKit registry cache per Dockerfile target. Cached builds read from
# it; no-cache nightly/release builds skip --cache-from and pass --no-cache so
# upstream base/package updates are picked up. Only trusted non-PR builds
# (main, releases/vX.Y.Z, or GitHub merge queue) write back to it so untrusted
# PRs and feature branches cannot poison it (and fresh nightly/release builds
# refresh the shared cache).
CACHE_REF="${IMAGE_REPO}:buildcache-${TARGET}"
CACHE_ARGS=()
if [[ "${USE_NO_CACHE}" == true ]]; then
  CACHE_ARGS+=(--no-cache)
else
  CACHE_ARGS+=(--cache-from "type=registry,ref=${CACHE_REF}")
fi
if [[ "${BUILDKITE_PULL_REQUEST:-}" == "false" ]] && {
  [[ "${BUILDKITE_BRANCH:-}" == "main" ]] \
    || [[ "${BUILDKITE_BRANCH:-}" =~ ${RELEASE_BRANCH_REGEX} ]] \
    || [[ -n "${BUILDKITE_MERGE_QUEUE_BASE_BRANCH:-}" ]]
}; then
  CACHE_ARGS+=(--cache-to "type=registry,ref=${CACHE_REF},mode=max,image-manifest=true,oci-mediatypes=true")
fi

if [ -z "${CANARY_LEG}" ]; then
  echo "--- Building and Pushing Docker Image: ${BASE_IMAGE_TAG} (target: ${TARGET})"
  # Run build_image.sh with BuildKit cache and direct --push so BuildKit streams
  # layers straight to Artifact Registry without unpacking into the local daemon
  # (avoiding local unpack + separate docker push + docker rmi).
  ./docker/build_image.sh --target "${TARGET}" -t "${BASE_IMAGE_TAG}" -c "${VLLM_COMMIT_HASH}" \
    "${BUILD_LABEL_ARGS[@]}" "${CACHE_ARGS[@]}" --push

  publish_ci_marker_tag

  # Publish image tag metadata for downstream test steps
  buildkite-agent meta-data set "CI_IMAGE_TAG${IMAGE_SUFFIX}" "${BASE_IMAGE_TAG}"

  echo "--- Done setup_docker_env.sh"
  exit 0
fi

# ==============================================================================
# Nightly Canary Build: Single-Leg Layered Override
# ==============================================================================
case "${CANARY_LEG}" in
  torch-tpu)
    if [ -n "${TPU_SYNC_TORCH_VERSION_OVERRIDE:-}" ]; then
      echo "[FATAL] TPU_SYNC_TORCH_VERSION_OVERRIDE is set, but selected canary leg is '${CANARY_LEG}' (expected tpu-sync)." >&2
      exit 1
    fi
    OVERRIDE_PACKAGE="torch-tpu"
    WHEEL_PREFIX="torch_tpu"
    TAG_PREFIX="torch-tpu"
    EXTRA_TAG_PREFIX=""
    OVERRIDE_VERSION="${TORCH_TPU_VERSION_OVERRIDE:-}"
    VERSION_META_KEY="TORCH_TPU_VERSION"
    ;;
  tpu-sync)
    if [ -n "${TORCH_TPU_VERSION_OVERRIDE:-}" ]; then
      echo "[FATAL] TORCH_TPU_VERSION_OVERRIDE is set, but selected canary leg is '${CANARY_LEG}' (expected torch-tpu)." >&2
      exit 1
    fi
    OVERRIDE_PACKAGE="tpu-sync-torch"
    WHEEL_PREFIX="tpu_sync_torch"
    TAG_PREFIX="tpu-sync"
    EXTRA_TAG_PREFIX="tpu-sync-torch"
    OVERRIDE_VERSION="${TPU_SYNC_TORCH_VERSION_OVERRIDE:-}"
    VERSION_META_KEY="TPU_SYNC_TORCH_VERSION"
    ;;
  *)
    echo "[FATAL] Unsupported TORCHTPU_NIGHTLY_LEG '${CANARY_LEG}'; expected torch-tpu or tpu-sync." >&2
    exit 1
    ;;
esac

# BASE_IMAGE_OVERRIDE=<image> (the dev target only): layer the wheel over that
# image instead of this commit's own image, so a failure points at the bumped
# wheel alone. Meant for the qualified LKG dev image,
# <registry>/vllm-torchtpu-dev:lkg, once vllm-torchtpu-nightly publishes it.
# The steps come from this build's pipeline files and run the image's code, so
# the build has to be of the commit the image was built from: the image's
# org.opencontainers.image.revision label (release/lib.sh image_revision_label)
# must equal BUILDKITE_COMMIT, or the build fails before anything is built. A
# tag is pinned to its digest first, so every step of the build tests the same
# base. The -prod image (a NIGHTLY=1 canary builds it) stays per-commit.
if [[ -n "${BASE_IMAGE_OVERRIDE:-}" && -z "${IMAGE_SUFFIX}" ]]; then
  # Resolve the digest even for a digest reference, so a missing image fails
  # here rather than in the delta build.
  BASE_DIGEST="$(registry_digest "${BASE_IMAGE_OVERRIDE}")" || {
    echo "[FATAL] Could not resolve BASE_IMAGE_OVERRIDE=${BASE_IMAGE_OVERRIDE} (missing, or the registry is unreachable)." >&2
    exit 1
  }
  if [[ ! "${BASE_DIGEST}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "[FATAL] BASE_IMAGE_OVERRIDE=${BASE_IMAGE_OVERRIDE} resolved to '${BASE_DIGEST}', not a sha256 digest." >&2
    exit 1
  fi
  BASE_NAME="${BASE_IMAGE_OVERRIDE%@*}"
  # Drop the tag, not a registry port: a tag is a ':' after the last '/'.
  if [[ "${BASE_NAME##*/}" == *:* ]]; then
    BASE_NAME="${BASE_NAME%:*}"
  fi
  BASE_IMAGE_TAG="${BASE_NAME}@${BASE_DIGEST}"
  BASE_REVISION="$(docker buildx imagetools inspect "${BASE_IMAGE_TAG}" \
    --format '{{index .Image.Config.Labels "org.opencontainers.image.revision"}}')" || {
    echo "[FATAL] Could not read the commit label of ${BASE_IMAGE_TAG}." >&2
    exit 1
  }
  if [[ "${BASE_REVISION}" != "${COMMIT_HASH}" ]]; then
    echo "[FATAL] BASE_IMAGE_OVERRIDE ${BASE_IMAGE_TAG} was built from commit '${BASE_REVISION:-<no org.opencontainers.image.revision label>}', but this build is of ${COMMIT_HASH}. Run the canary at the image's commit, so its pipeline files and the image agree." >&2
    exit 1
  fi
  BASE_TAG="base-${BASE_DIGEST:7:12}"
  echo "--- Base image given: ${BASE_IMAGE_TAG} (from ${BASE_IMAGE_OVERRIDE})"
  buildkite-agent annotate --style info --context "canary-base-image" \
    "Canary base image: \`${BASE_IMAGE_TAG}\` (from \`${BASE_IMAGE_OVERRIDE}\`)" || true
else
  echo "--- Ensuring Base Docker Image is available: ${BASE_IMAGE_TAG}"
  if ! docker pull "${BASE_IMAGE_TAG}" 2>/dev/null; then
    echo "Base image not found in registry. Building base image: ${BASE_IMAGE_TAG}"
    ./docker/build_image.sh --target "${TARGET}" -t "${BASE_IMAGE_TAG}" -c "${VLLM_COMMIT_HASH}" \
      "${BUILD_LABEL_ARGS[@]}" "${CACHE_ARGS[@]}"
    echo "Pushing base image to registry..."
    docker push "${BASE_IMAGE_TAG}"
  else
    echo "Reusing prebuilt base image from registry: ${BASE_IMAGE_TAG}"
  fi
fi

echo "--- Resolving ${OVERRIDE_PACKAGE} nightly wheel for Python 3.12 (leg: ${CANARY_LEG})"
REGISTRY_URL="https://us-python.pkg.dev/ml-oss-artifacts-transient/torch-tpu-virtual-registry/simple"

# Acquire registry access token from VM metadata server if not already provided
if [ -z "${ACCESS_TOKEN:-}" ]; then
  if command -v curl >/dev/null 2>&1; then
    METADATA_TOKEN_JSON="$(curl -sf -H "Metadata-Flavor: Google" \
      "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token" \
      || true)"
    ACCESS_TOKEN="$(printf '%s' "${METADATA_TOKEN_JSON}" | \
      sed -nE 's/.*"access_token"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/p')"
  fi
  if [ -z "${ACCESS_TOKEN:-}" ] && command -v gcloud >/dev/null 2>&1; then
    ACCESS_TOKEN="$(gcloud auth print-access-token 2>/dev/null || true)"
  fi
  if [ -n "${ACCESS_TOKEN:-}" ]; then
    export ACCESS_TOKEN
  fi
fi

if [ -z "${ACCESS_TOKEN:-}" ]; then
  echo "[FATAL] Canary leg '${CANARY_LEG}' is enabled, but missing ACCESS_TOKEN and failed to obtain one via metadata server." >&2
  exit 1
fi

resolve_latest_cp312_wheel_version() {
  local dist_pkg="$1"
  local wheel_prefix="$2"
  local raw_html version

  raw_html="$(curl -f -s -H "Authorization: Bearer ${ACCESS_TOKEN}" "${REGISTRY_URL}/${dist_pkg}/")" || {
    echo "[FATAL] Failed to fetch ${dist_pkg} package index from ${REGISTRY_URL}/${dist_pkg}/" >&2
    exit 1
  }
  # PEP 427 wheel names separate fields with '-'; match up to -cp312 without
  # '-' inside the version segment so -cp312-cp312- is not partially kept.
  version="$({ echo "${raw_html}" | grep -oE "${wheel_prefix}-[0-9a-zA-Z.+_]+-cp312" || true; } | sed "s/^${wheel_prefix}-//;s/-cp312\$//" | sort -V | tail -n 1)"
  if [ -z "${version}" ]; then
    echo "[FATAL] Canary leg '${CANARY_LEG}' is enabled, but failed to resolve a cp312 wheel for ${dist_pkg}!" >&2
    exit 1
  fi
  echo "${version}"
}

if [ -z "${OVERRIDE_VERSION}" ]; then
  OVERRIDE_VERSION="$(resolve_latest_cp312_wheel_version "${OVERRIDE_PACKAGE}" "${WHEEL_PREFIX}")" || exit 1
fi

echo "Resolved ${OVERRIDE_PACKAGE} version: ${OVERRIDE_VERSION}"

# Docker tag names forbid '+'; sanitize '+' to '_' for image tagging
OVERRIDE_TAG_VERSION="${OVERRIDE_VERSION//+/_}"

# Image tag names follow the ${BASE_TAG}-${TAG_PREFIX}_${VERSION} convention.
OVERRIDE_IMAGE_TAG="${IMAGE_REPO}:${BASE_TAG}-${TAG_PREFIX}_${OVERRIDE_TAG_VERSION}"
DOCKER_TAG_ARGS=(-t "${OVERRIDE_IMAGE_TAG}")
IMAGES_TO_PUSH=("${OVERRIDE_IMAGE_TAG}")
if [ -n "${EXTRA_TAG_PREFIX}" ]; then
  EXTRA_IMAGE_TAG="${IMAGE_REPO}:${BASE_TAG}-${EXTRA_TAG_PREFIX}_${OVERRIDE_TAG_VERSION}"
  DOCKER_TAG_ARGS+=(-t "${EXTRA_IMAGE_TAG}")
  IMAGES_TO_PUSH+=("${EXTRA_IMAGE_TAG}")
fi

echo "--- Building Delta Image (${OVERRIDE_PACKAGE}): ${OVERRIDE_IMAGE_TAG}"
DOCKER_BUILDKIT=1 docker build \
  --progress=plain \
  -f "docker/Dockerfile.override" \
  "${DOCKER_TAG_ARGS[@]}" \
  --build-arg BASE_IMAGE="${BASE_IMAGE_TAG}" \
  --build-arg OVERRIDE_PACKAGE="${OVERRIDE_PACKAGE}" \
  --build-arg OVERRIDE_VERSION="${OVERRIDE_VERSION}" \
  --secret "id=gcloud_token,env=ACCESS_TOKEN" \
  .

echo "--- Pushing Delta Image (${OVERRIDE_PACKAGE}) to Registry"
for image_tag in "${IMAGES_TO_PUSH[@]}"; do
  docker push "${image_tag}"
done

# Publish image tag metadata for downstream test steps without overwriting
# non-prod keys when building TARGET=prod.
buildkite-agent meta-data set "CI_IMAGE_TAG${IMAGE_SUFFIX}" "${OVERRIDE_IMAGE_TAG}"
buildkite-agent meta-data set "${VERSION_META_KEY}" "${OVERRIDE_VERSION}"

buildkite-agent annotate \
  ":rocket: Canary testing ${OVERRIDE_PACKAGE} \`${OVERRIDE_VERSION}\`" \
  --style "info" \
  --context "canary-${TAG_PREFIX}" || true

echo "--- Cleaning up local built images"
docker rmi "${IMAGES_TO_PUSH[@]}" || true

echo "--- Done setup_docker_env.sh"
