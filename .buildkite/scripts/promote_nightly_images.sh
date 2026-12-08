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

# Step 4 of vllm-torchtpu-nightly (pipeline_nightly_qualify.yml): once the
# functional and performance builds of the candidate images passed, copy those
# exact digests - never a rebuild - to GAR:
#   vllm-torchtpu-{ci,dev,prod}:latest, :nightly-YYYYMMDD, :lkg
#   (and the legacy torchtpu-vllm-{ci,dev,prod}:latest, :nightly-YYYYMMDD)
# The lkg tags move last, and vllm-torchtpu-dev:lkg - the one this script reads
# to order commits - moves last of all, so it only ever names a build whose
# every tag moved. Its org.opencontainers.image.revision label is the commit.
#
# The step runs one at a time (concurrency_group), and a commit older than the
# current lkg is skipped, so a slow run never moves the tags back. Only when it
# promoted does it upload pipeline_nightly_publish.yml: Docker Hub (through
# vllm-torchtpu-release, whose queue alone holds the token), the experimental
# image and the canaries.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../release/lib.sh"

REGISTRY="${NIGHTLY_REGISTRY:-us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu}"
if [[ "${REGISTRY}" != *.pkg.dev/* ]]; then
  die "NIGHTLY_REGISTRY must be a GAR (*.pkg.dev/*) registry, got '${REGISTRY}'."
fi
# The SHA build_candidate_images.sh resolved (BUILDKITE_COMMIT can read "HEAD").
COMMIT="$(buildkite-agent meta-data get nightly-commit)"
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]] || die "nightly-commit '${COMMIT}' is not a full commit SHA."
DATE="$(buildkite-agent meta-data get nightly-date)"
VLLM_REF="$(buildkite-agent meta-data get nightly-vllm-ref)"
LKG_DEV="${REGISTRY}/vllm-torchtpu-dev:lkg"
# dev last: it is the ordering pointer (see above).
TARGETS=(ci prod dev)
# The candidate digest reference of each target, as CANDIDATE_<target>.
for target in "${TARGETS[@]}"; do
  ref="$(buildkite-agent meta-data get "nightly-candidate-${target}")"
  [[ "${ref}" == *@sha256:* ]] \
    || die "nightly-candidate-${target} '${ref}' is not a digest reference."
  printf -v "CANDIDATE_${target}" '%s' "${ref}"
done
candidate() {
  local var="CANDIDATE_$1"
  echo "${!var}"
}

echo "--- :mag: Checking ${COMMIT:0:12} against the current lkg"
LKG_COMMIT="$(image_label "${LKG_DEV}" "${IMAGE_REVISION_KEY}")"
ORDER="$(commit_order "${COMMIT}" "${LKG_COMMIT}")"
case "${ORDER}" in
  first) echo "No lkg (or no ${IMAGE_REVISION_KEY} label on it) yet; promoting." ;;
  same) echo "lkg is already ${COMMIT:0:12}; promoting again (a retry)." ;;
  newer) echo "lkg ${LKG_COMMIT:0:12} is an ancestor of ${COMMIT:0:12}; promoting." ;;
  older)
    msg="Not promoting \`${COMMIT:0:12}\`: lkg is already the newer \`${LKG_COMMIT:0:12}\`."
    echo "${msg}"
    buildkite-agent annotate --style warning --context nightly-promote "${msg}"
    exit 0
    ;;
esac

ROWS=""
for target in "${TARGETS[@]}"; do
  echo "--- :docker: Promoting ${target}"
  copy_by_digest "$(candidate "${target}")" \
    "${REGISTRY}/vllm-torchtpu-${target}:latest" \
    "${REGISTRY}/vllm-torchtpu-${target}:nightly-${DATE}" \
    "${REGISTRY}/torchtpu-vllm-${target}:latest" \
    "${REGISTRY}/torchtpu-vllm-${target}:nightly-${DATE}"
  ROWS+="| ${target} | \`$(digest_of "$(candidate "${target}")")\` |"$'\n'
done

# Last, so lkg only ever names a build whose every tag moved.
for target in "${TARGETS[@]}"; do
  copy_by_digest "$(candidate "${target}")" "${REGISTRY}/vllm-torchtpu-${target}:lkg"
done

buildkite-agent annotate --style success --context nightly-promote <<EOF
Promoted \`${COMMIT:0:12}\` (vLLM \`${VLLM_REF}\`) to GAR \`latest\`, \`nightly-${DATE}\` and \`lkg\`.

| target | digest |
|---|---|
${ROWS}
EOF

# The steps that build on what was just promoted. Their env is interpolated
# from here at upload time.
PROMOTED_DEV_IMAGE="$(candidate dev)"
NIGHTLY_DATE="${DATE}"
NIGHTLY_VLLM_REF="${VLLM_REF}"
NIGHTLY_COMMIT="${COMMIT}"
export PROMOTED_DEV_IMAGE NIGHTLY_DATE NIGHTLY_VLLM_REF NIGHTLY_COMMIT
buildkite-agent pipeline upload "${REPO_ROOT}/.buildkite/pipeline_nightly_publish.yml"
