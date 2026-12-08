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

# Copy the qualified nightly dev image to Docker Hub as nightly and
# nightly-YYYYMMDD-<commit>-<vllm>, by digest. vllm-torchtpu-nightly triggers
# this (pipeline_nightly_publish.yml) on the release queue, the only one that
# can read the Docker Hub token, with:
#   NIGHTLY_DOCKERHUB_IMAGE  the promoted dev image, <repo>@sha256:...
#   NIGHTLY_DATE             its nightly date, YYYYMMDD
#   NIGHTLY_VLLM_REF         the vLLM ref it was built with
#   NIGHTLY_COMMIT           the commit it was built from (a full SHA)
#
# A commit older than the one Docker Hub nightly already has (its
# org.opencontainers.image.revision label) is skipped, so a slow run never moves
# nightly back.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/lib.sh"

SRC="${NIGHTLY_DOCKERHUB_IMAGE:?NIGHTLY_DOCKERHUB_IMAGE must be set}"
[[ "${SRC}" == *@sha256:* ]] || die "NIGHTLY_DOCKERHUB_IMAGE '${SRC}' is not a digest reference."
DATE="${NIGHTLY_DATE:?NIGHTLY_DATE must be set}"
VLLM_REF="${NIGHTLY_VLLM_REF:?NIGHTLY_VLLM_REF must be set}"
COMMIT="${NIGHTLY_COMMIT:?NIGHTLY_COMMIT must be set}"
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]] || die "NIGHTLY_COMMIT '${COMMIT}' is not a full commit SHA."
DEST="docker.io/${RELEASE_DOCKERHUB_REPO}"
if [[ "${VLLM_REF}" =~ ^[0-9a-f]{40}$ ]]; then
    VLLM_REF="${VLLM_REF:0:7}"
fi
DATE_TAG="nightly-${DATE}-${COMMIT:0:7}-${VLLM_REF}"

# A throwaway Docker config: Docker Hub's login never touches the agent's own,
# which keeps the gcloud helper that reads the image from GAR.
AGENT_DOCKER_CONFIG="${DOCKER_CONFIG:-${HOME}/.docker}"
DOCKER_CONFIG="$(mktemp -d)"
export DOCKER_CONFIG
trap 'docker logout >/dev/null 2>&1 || true; rm -rf "${DOCKER_CONFIG:?}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ -f "${AGENT_DOCKER_CONFIG}/config.json" ]] && cp "${AGENT_DOCKER_CONFIG}/config.json" "${DOCKER_CONFIG}/"
dockerhub_login "${DOCKER_CONFIG}" "${RELEASE_DOCKERHUB_USERNAME}"

echo "--- :mag: Checking ${COMMIT:0:12} against ${DEST}:nightly"
CURRENT="$(image_label "${DEST}:nightly" "${IMAGE_REVISION_KEY}")"
if [[ "$(commit_order "${COMMIT}" "${CURRENT}")" == older ]]; then
    msg="Not moving \`${DEST}:nightly\`: it is already the newer \`${CURRENT:0:12}\`."
    echo "${msg}"
    buildkite-agent annotate --style warning --context nightly-dockerhub "${msg}"
    exit 0
fi

echo "--- :docker: Copying ${SRC} to ${DEST}:${DATE_TAG} and :nightly"
copy_by_digest "${SRC}" "${DEST}:${DATE_TAG}" "${DEST}:nightly"

echo "--- :mag: Checking the digest on Docker Hub"
got="$(registry_digest "${DEST}:nightly")"
[[ "${got}" == "$(digest_of "${SRC}")" ]] \
    || die "${DEST}:nightly is ${got}, not the qualified $(digest_of "${SRC}")."
buildkite-agent annotate --style success --context nightly-dockerhub \
    "Published \`${DEST}:nightly\` and \`:${DATE_TAG}\` = \`${got}\`."
