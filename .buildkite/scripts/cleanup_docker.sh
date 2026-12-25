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

# Every docker removal below is best-effort and tolerates failure. An agent
# runs one job at a time, but a container started with `docker run --rm` is
# removed by the daemon asynchronously -- after
# `docker run` has already returned and the job has finished. So the next job
# on that agent can reach this cleanup while the previous container is still
# being torn down: `docker ps -a` still lists it, and `docker rm -f` then
# fails with "removal ... is already in progress". Under `set -e` that aborts
# the caller before any test runs, turning housekeeping into a red build.
# A resource that is already being removed is the outcome we wanted.
# TODO: after 11/31/2026, remove torchtpu-vllm and torchtpu-vllm-local
TARGET_IMAGES=("vllm-torchtpu" "torchtpu-vllm" "vllm-torchtpu-local" "torchtpu-vllm-local")

echo "=== Starting Docker resource cleanup ==="
echo "Target images: ${TARGET_IMAGES[*]}"

for IMG in "${TARGET_IMAGES[@]}"; do
  # Not "---...": Buildkite reads a leading `---` as a log group header, so a
  # plain dashed rule silently opens three anonymous groups per run.
  echo "========================================"
  echo "Cleaning up images matching: ${IMG}"

  # Get image IDs matching either exact name or registry repository name
  # e.g., "vllm-torchtpu" or ".../.../vllm-torchtpu"
  OLD_IMAGES=$(docker images --format '{{.Repository}} {{.ID}}' | awk -v img="${IMG}" '$1 == img || $1 ~ "/"img"$" {print $2}' | sort -u)

  if [[ -n "$OLD_IMAGES" ]]; then
    echo "Found matching images. Checking for dependent containers..."

    TOTAL_CONTAINERS=""
    for img_id in $OLD_IMAGES; do
      TOTAL_CONTAINERS="$TOTAL_CONTAINERS $(docker ps -a -q --filter "ancestor=$img_id")"
    done

    CLEANED_CONTAINERS=$(echo "$TOTAL_CONTAINERS" | tr ' ' '\n' | grep -v '^$' | sort -u || true)
    if [[ -n "$CLEANED_CONTAINERS" ]]; then
      echo "Removing leftover containers using ${IMG} image(s)..."
      echo "$CLEANED_CONTAINERS" | xargs -r docker rm -f || true
    fi

    echo "Removing old ${IMG} image(s)..."
    echo "$OLD_IMAGES" | xargs -r docker rmi -f >/dev/null 2>&1 || true
  else
    echo "No images matching ${IMG} found to clean up."
  fi
done

echo "========================================"
echo "Pruning old Docker build cache..."
# Preserve warm BuildKit layers (Rust router, uv deps, base OS) across builds on
# this runner while bounding disk usage to ~20% of Docker's data-root filesystem
# (minimum 10GB), matching the host periodic cache cleanup policy.
DOCKER_ROOT=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || true)
if [[ -z "${DOCKER_ROOT}" || ! -d "${DOCKER_ROOT}" ]]; then
  DOCKER_ROOT="/"
fi
ROOT_SIZE_GB=$(df -BG --output=size "${DOCKER_ROOT}" 2>/dev/null | tail -n 1 | tr -dc '0-9' || true)
KEEP_CACHE_GB=$(( ${ROOT_SIZE_GB:-100} * 20 / 100 ))
if (( KEEP_CACHE_GB < 10 )); then
  KEEP_CACHE_GB=10
fi
docker builder prune -f --keep-storage "${KEEP_CACHE_GB}GB" >/dev/null 2>&1 || true

echo "=== Cleanup complete ==="
