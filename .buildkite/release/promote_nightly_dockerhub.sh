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
# nightly-YYYYMMDD-<commit>-<vllm>, by digest. It is the nightly_dockerhub step
# of release/pipeline.yml, on the release queue (the only one that can read the
# Docker Hub token); vllm-torchtpu-nightly triggers that build from
# pipeline_nightly_publish.yml with:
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

# Docker Hub nightly is main's, and only ever the dev image
# vllm-torchtpu-nightly qualified: our GAR's, by digest.
[[ "${BUILDKITE_BRANCH:-}" == main ]] \
    || die "Docker Hub nightly is published from main only, not '${BUILDKITE_BRANCH:-}'."
SRC="${NIGHTLY_DOCKERHUB_IMAGE:?NIGHTLY_DOCKERHUB_IMAGE must be set}"
# Pinned here, not read from RELEASE_GAR: the triggering CI build sets this
# build's env, so it could otherwise name its own registry as "ours".
NIGHTLY_SOURCE_GAR="us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu"
[[ "${SRC}" == "${NIGHTLY_SOURCE_GAR}/vllm-torchtpu-dev@sha256:"* ]] \
    || die "NIGHTLY_DOCKERHUB_IMAGE '${SRC}' is not a ${NIGHTLY_SOURCE_GAR}/vllm-torchtpu-dev digest reference."
DATE="${NIGHTLY_DATE:?NIGHTLY_DATE must be set}"
VLLM_REF="${NIGHTLY_VLLM_REF:?NIGHTLY_VLLM_REF must be set}"
COMMIT="${NIGHTLY_COMMIT:?NIGHTLY_COMMIT must be set}"
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]] || die "NIGHTLY_COMMIT '${COMMIT}' is not a full commit SHA."
# The commit this build checked out, which the settings step checked is on
# main; NIGHTLY_COMMIT comes from the triggering build.
CHECKOUT="$(git rev-parse HEAD)"
[[ "${COMMIT}" == "${CHECKOUT}" ]] \
    || die "NIGHTLY_COMMIT ${COMMIT} is not this build's commit ${CHECKOUT}."
[[ "${DATE}" =~ ^[0-9]{8}$ ]] || die "NIGHTLY_DATE '${DATE}' is not YYYYMMDD."
[[ "${VLLM_REF}" =~ ^[A-Za-z0-9._-]+$ ]] || die "NIGHTLY_VLLM_REF '${VLLM_REF}' is not a vLLM ref."
# The destination is the release side's to choose, never the triggering CI
# build's: this runs with the release Docker Hub token.
[[ "${RELEASE_DOCKERHUB_REPO}" == "vllm/vllm-torchtpu" ]] \
    || die "Docker Hub nightly goes to vllm/vllm-torchtpu only, not '${RELEASE_DOCKERHUB_REPO}'."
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

echo "--- :mag: Checking ${SRC} was built from ${COMMIT:0:12}"
SRC_COMMIT="$(image_label "${SRC}" "${IMAGE_REVISION_KEY}")"
[[ "${SRC_COMMIT}" == "${COMMIT}" ]] \
    || die "${SRC} was built from '${SRC_COMMIT}', not NIGHTLY_COMMIT ${COMMIT}."

echo "--- :mag: Checking ${COMMIT:0:12} against ${DEST}:nightly"
CURRENT="$(image_label "${DEST}:nightly" "${IMAGE_REVISION_KEY}")"
# Assigned first, so a commit_order failure (diverged histories, a failed
# fetch) stops the script instead of reading as "not older".
ORDER="$(commit_order "${COMMIT}" "${CURRENT}")"
if [[ "${ORDER}" == older ]]; then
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
