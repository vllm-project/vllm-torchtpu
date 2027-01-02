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

# Step 1 of vllm-torchtpu-nightly (pipeline_nightly.yml): build the ci, dev and
# prod images of this commit once, smoke-check prod, and push them to GAR under
# an immutable candidate tag. latest, nightly and lkg do not move here:
# promote_nightly_images.sh copies these exact digests once the functional and
# performance builds of them pass.
#
# Records, as Buildkite meta-data, each image's digest reference
# (nightly-candidate-<target>), the build date (nightly-date, so a promotion
# that finishes after midnight keeps the build's date) and the vLLM ref, then
# uploads pipeline_nightly_qualify.yml with the dev and prod digests as
# CANDIDATE_DEV_IMAGE and CANDIDATE_PROD_IMAGE, and NIGHTLY_OWNS_REPORT (1 for
# the scheduled build only).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../release/lib.sh"

REGISTRY="${NIGHTLY_REGISTRY:-${VLLM_TORCHTPU_GAR}}"
if [[ "${REGISTRY}" != *.pkg.dev/* ]]; then
  die "NIGHTLY_REGISTRY must be a GAR (*.pkg.dev/*) registry, got '${REGISTRY}'."
fi
# Only main is qualified and promoted. Fail rather than pass an empty build, so
# a green vllm-torchtpu-nightly build always means main was qualified.
if [[ -n "${BUILDKITE_BRANCH:-}" && "${BUILDKITE_BRANCH}" != "main" ]]; then
  die "vllm-torchtpu-nightly qualifies main only, not '${BUILDKITE_BRANCH}'."
fi
# The checked-out commit: BUILDKITE_COMMIT reads "HEAD" on a scheduled or
# hand-started build. Every later step and trigger gets this exact SHA
# (meta-data nightly-commit, NIGHTLY_COMMIT), so the children test this commit
# even if main moves on.
COMMIT="$(image_revision "${REPO_ROOT}")"
DATE="$(date +%Y%m%d)"
# The pyproject.toml pin, which build_image.sh builds with.
VLLM_REF="$(python3 "${SCRIPT_DIR}/bootstrap.py" vllm-pin)"
CANDIDATE_TAG="candidate-${DATE}-${COMMIT:0:12}-${BUILDKITE_BUILD_NUMBER:-local}"

echo "--- Cleaning up old Docker images and cache"
bash "${SCRIPT_DIR}/cleanup_docker.sh"

cd "${REPO_ROOT}"

# Build ci first with --no-cache so base/deps-builder/router-build/ci are fresh,
# then let dev and prod reuse those just-built parent layers.
ROWS=""
for target in ci dev prod; do
  image="${REGISTRY}/vllm-torchtpu-${target}:${CANDIDATE_TAG}"
  build_args=(
    --target "${target}"
    -t "${image}"
    -c "${VLLM_REF}"
    --label "$(image_revision_label "${COMMIT}")"
    --label "org.opencontainers.image.source=https://github.com/vllm-project/vllm-torchtpu"
    --label "io.vllm.torchtpu.vllm-ref=${VLLM_REF}"
  )
  if [[ "${target}" == "ci" ]]; then
    build_args+=(--no-cache)
  fi
  echo "--- :docker: Building ${image}"
  ./docker/build_image.sh "${build_args[@]}"

  if [[ "${target}" == "prod" ]]; then
    # A fast check that the image users run can import the package, before
    # it is pushed; the functional build then serves this prod digest on TPUs
    # (CI_IMAGE_PROD) and both builds test the dev digest.
    echo "--- :mag: Smoke-checking ${image}"
    timeout 600 docker run --rm --entrypoint python3 "${image}" -c '
import importlib.metadata as md
import vllm_torchtpu
print("vllm_torchtpu", vllm_torchtpu.__file__, "vllm", md.version("vllm"))
' || die "the prod image failed its smoke check; nothing was pushed for it."
  fi

  echo "--- :docker: Pushing ${image}"
  ref="$(push_and_digest "${image}")"
  buildkite-agent meta-data set "nightly-candidate-${target}" "${ref}"
  ROWS+="| ${target} | \`${image}\` | \`$(digest_of "${ref}")\` |"$'\n'

  if [[ "${target}" == "dev" ]]; then
    CANDIDATE_DEV_IMAGE="${ref}"
  elif [[ "${target}" == "prod" ]]; then
    CANDIDATE_PROD_IMAGE="${ref}"
  fi
  docker rmi "${image}" >/dev/null 2>&1 || true
done

buildkite-agent meta-data set nightly-commit "${COMMIT}"
buildkite-agent meta-data set nightly-date "${DATE}"
buildkite-agent meta-data set nightly-vllm-ref "${VLLM_REF}"
buildkite-agent annotate --style info --context nightly-candidates <<EOF
Candidate images of \`${COMMIT:0:12}\` (vLLM \`${VLLM_REF}\`), not yet qualified:

| target | tag | digest |
|---|---|---|
${ROWS}
EOF

# Only the scheduled nightly owns the nightly report (KUBE_OWNS_NIGHTLY); a
# build started by hand re-qualifies without committing support matrices.
NIGHTLY_OWNS_REPORT=0
if [[ "${BUILDKITE_SOURCE:-}" == "schedule" ]]; then
  NIGHTLY_OWNS_REPORT=1
fi

echo "--- :pipeline: Uploading the qualification steps for ${CANDIDATE_DEV_IMAGE}"
NIGHTLY_COMMIT="${COMMIT}"
export CANDIDATE_DEV_IMAGE CANDIDATE_PROD_IMAGE NIGHTLY_OWNS_REPORT NIGHTLY_COMMIT
buildkite-agent pipeline upload "${REPO_ROOT}/.buildkite/pipeline_nightly_qualify.yml"
