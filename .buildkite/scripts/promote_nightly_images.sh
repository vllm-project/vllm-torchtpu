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
# exact digests - never a rebuild - to
#   GAR         vllm-torchtpu-{ci,dev,prod}:latest, :nightly-YYYYMMDD, :lkg
#               (and the legacy torchtpu-vllm-{ci,dev,prod}:latest, :nightly-YYYYMMDD)
#   Docker Hub  dev as :nightly and :nightly-YYYYMMDD-<commit>-<vllm>
#               (with PUBLISH_DOCKERHUB=1)
# The lkg tags move last, so lkg always names a fully promoted build. The lkg
# dev image's org.opencontainers.image.revision label records the qualified
# commit, which the ordering check below reads.
#
# The step runs one at a time (concurrency_group), and a commit older than the
# current lkg is skipped, so a slow run never moves the tags back.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../release/lib.sh"

REGISTRY="${NIGHTLY_REGISTRY:-us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu}"
if [[ "${REGISTRY}" != *.pkg.dev/* ]]; then
  die "NIGHTLY_REGISTRY must be a GAR (*.pkg.dev/*) registry, got '${REGISTRY}'."
fi
PUBLISH_DOCKERHUB="${PUBLISH_DOCKERHUB:-0}"
COMMIT="${BUILDKITE_COMMIT:?BUILDKITE_COMMIT must be set}"
DATE="$(buildkite-agent meta-data get nightly-date)"
VLLM_REF="$(buildkite-agent meta-data get nightly-vllm-ref)"
REVISION_LABEL="org.opencontainers.image.revision"
LKG_DEV="${REGISTRY}/vllm-torchtpu-dev:lkg"
# The candidate digest reference of each target, as CANDIDATE_<target>.
for target in ci dev prod; do
  ref="$(buildkite-agent meta-data get "nightly-candidate-${target}")"
  [[ "${ref}" == *@sha256:* ]] \
    || die "nightly-candidate-${target} '${ref}' is not a digest reference."
  printf -v "CANDIDATE_${target}" '%s' "${ref}"
done
candidate() {
  local var="CANDIDATE_$1"
  echo "${!var}"
}

# A throwaway Docker config: a copy of the agent's (for the GAR credential
# helper) that the Docker Hub login below never leaks out of.
AGENT_DOCKER_CONFIG="${DOCKER_CONFIG:-${HOME}/.docker}"
DOCKER_CONFIG="$(mktemp -d)"
export DOCKER_CONFIG
trap 'docker logout >/dev/null 2>&1 || true; rm -rf "${DOCKER_CONFIG:?}"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ -f "${AGENT_DOCKER_CONFIG}/config.json" ]] && cp "${AGENT_DOCKER_CONFIG}/config.json" "${DOCKER_CONFIG}/"

# The value of label $2 on image $1: nothing if the image does not exist or has
# no such label. Any other failure to read it (auth, network, a bad response)
# fails the step, so a run can never mistake "could not read lkg" for "no lkg"
# and move the tags back. Handles both a single-platform image and an index.
image_label() {
  local out err
  err="$(mktemp)"
  if ! out="$(docker buildx imagetools inspect "$1" --format '{{json .Image}}' 2>"${err}")"; then
    if grep -qiE ": not found$|manifest unknown|name unknown" "${err}"; then
      rm -f "${err}"
      return 0
    fi
    cat "${err}" >&2
    rm -f "${err}"
    die "cannot read $1 to check its ${2}; not promoting."
  fi
  rm -f "${err}"
  printf '%s' "${out}" | python3 -c '
import json, sys
data = json.load(sys.stdin)
images = [data] if "config" in data or "rootfs" in data else list(data.values())
labels = (images[0].get("config") or {}).get("Labels") or {} if images else {}
print(labels.get(sys.argv[1], ""))
' "$2" || die "cannot parse the labels of $1; not promoting."
}

manifest_digest() {
  docker buildx imagetools inspect "$1" --format '{{json .Manifest}}' \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["digest"])'
}

echo "--- :mag: Checking ${COMMIT:0:12} against the current lkg"
LKG_COMMIT="$(image_label "${LKG_DEV}" "${REVISION_LABEL}")"
if [[ -z "${LKG_COMMIT}" ]]; then
  echo "No lkg (or no ${REVISION_LABEL} label on it) yet; promoting."
elif [[ "${LKG_COMMIT}" == "${COMMIT}" ]]; then
  echo "lkg is already ${COMMIT:0:12}; promoting again (a retry)."
else
  # Ordering needs both commits and the history between them; a shallow CI
  # checkout has neither, so fetch the full history first.
  if [[ "$(git rev-parse --is-shallow-repository)" == "true" ]]; then
    git fetch --quiet --unshallow origin \
      || die "cannot unshallow the checkout to order ${LKG_COMMIT} against ${COMMIT}."
  fi
  if ! git cat-file -e "${LKG_COMMIT}^{commit}" 2>/dev/null; then
    git fetch --quiet origin "${LKG_COMMIT}" \
      || die "cannot fetch the lkg commit ${LKG_COMMIT} to order it against ${COMMIT}."
  fi
  if git merge-base --is-ancestor "${LKG_COMMIT}" "${COMMIT}"; then
    echo "lkg ${LKG_COMMIT:0:12} is an ancestor of ${COMMIT:0:12}; promoting."
  elif git merge-base --is-ancestor "${COMMIT}" "${LKG_COMMIT}"; then
    msg="Not promoting \`${COMMIT:0:12}\`: lkg is already the newer \`${LKG_COMMIT:0:12}\`."
    echo "${msg}"
    buildkite-agent annotate --style warning --context nightly-promote "${msg}"
    exit 0
  else
    die "lkg ${LKG_COMMIT} and ${COMMIT} are on diverged histories; not promoting."
  fi
fi

# Copy image $1 to every tag after it, keeping its manifest (and digest) as is.
copy_digest() {
  local src="$1"
  shift
  local args=()
  for tag in "$@"; do
    args+=(--tag "${tag}")
  done
  echo "--- :docker: Copying ${src} to $*"
  docker buildx imagetools create --prefer-index=false "${args[@]}" "${src}"
}

ROWS=""
for target in ci dev prod; do
  copy_digest "$(candidate "${target}")" \
    "${REGISTRY}/vllm-torchtpu-${target}:latest" \
    "${REGISTRY}/vllm-torchtpu-${target}:nightly-${DATE}" \
    "${REGISTRY}/torchtpu-vllm-${target}:latest" \
    "${REGISTRY}/torchtpu-vllm-${target}:nightly-${DATE}"
  ROWS+="| ${target} | \`$(digest_of "$(candidate "${target}")")\` |"$'\n'
done

DOCKERHUB_NOTE=""
if [[ "${PUBLISH_DOCKERHUB}" == "1" ]]; then
  DOCKERHUB_REPO="${DOCKERHUB_REPO:?DOCKERHUB_REPO must be set when PUBLISH_DOCKERHUB=1}"
  DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:?DOCKERHUB_USERNAME must be set when PUBLISH_DOCKERHUB=1}"
  dockerhub_login "${DOCKER_CONFIG}" "${DOCKERHUB_USERNAME}"
  short_vllm="${VLLM_REF}"
  if [[ "${short_vllm}" =~ ^[0-9a-f]{40}$ ]]; then
    short_vllm="${short_vllm:0:7}"
  fi
  dest="docker.io/${DOCKERHUB_REPO}"
  date_tag="nightly-${DATE}-${COMMIT:0:7}-${short_vllm}"
  dev_ref="$(candidate dev)"
  copy_digest "${dev_ref}" "${dest}:${date_tag}" "${dest}:nightly"
  echo "--- :mag: Checking the digest on Docker Hub"
  got="$(manifest_digest "${dest}:nightly")"
  [[ "${got}" == "$(digest_of "${dev_ref}")" ]] \
    || die "${dest}:nightly is ${got}, not the qualified $(digest_of "${dev_ref}")."
  DOCKERHUB_NOTE=$'\n'"Docker Hub: \`${dest}:nightly\` and \`:${date_tag}\`."
fi

# Last, so lkg only ever names a build whose every tag moved.
for target in ci dev prod; do
  copy_digest "$(candidate "${target}")" "${REGISTRY}/vllm-torchtpu-${target}:lkg"
done
# Set only once every tag moved: the experimental image step runs only when it
# is set, and builds from the dev image this run tagged nightly-YYYYMMDD.
buildkite-agent meta-data set nightly_date_tag "nightly-${DATE}"

buildkite-agent annotate --style success --context nightly-promote <<EOF
Promoted \`${COMMIT:0:12}\` (vLLM \`${VLLM_REF}\`) to GAR \`latest\`, \`nightly-${DATE}\` and \`lkg\`.${DOCKERHUB_NOTE}

| target | digest |
|---|---|
${ROWS}
EOF
