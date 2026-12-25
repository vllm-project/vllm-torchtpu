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

# Settle the release version and refuse a release that isn't ready, before
# anything is built.
#
#   version   RELEASE_VERSION (an rc, e.g. v0.30.0rc1) if set, else the branch:
#             releases/v0.30.0 -> 0.30.0. Every later step reads it from the
#             meta-data set here, so the images and wheels can't disagree.
#   commit    the checkout's HEAD (image_revision), not BUILDKITE_COMMIT, which
#             can read "HEAD". It is gated on CI below and stored in meta-data
#             (release-revision); the image and wheel builds fail if their
#             checkout differs (release_revision).
#   CI        CI passed a full nightly-style run of that commit: the
#             vllm-torchtpu-functional and vllm-torchtpu-performance builds
#             (which vllm-torchtpu-nightly triggers), or a NIGHTLY=1
#             vllm-torchtpu-ci build (ci_gate.py). RELEASE_SKIP_CI_GATE=1
#             skips it, with a warning.
#   PyPI      neither vllm-torchtpu-core nor vllm-torchtpu has this version yet.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/lib.sh"

REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "--- :label: Release version"
VERSION="$(resolve_release_version)"
REVISION="$(image_revision "${REPO_ROOT}")"
echo "vllm-torchtpu ${VERSION} at ${REVISION}"

echo "--- :white_check_mark: CI gate on ${REVISION:0:12}"
if [[ "${RELEASE_SKIP_CI_GATE:-0}" == "1" ]]; then
    CI_LINE="**skipped** (RELEASE_SKIP_CI_GATE=1)"
    buildkite-agent annotate --style warning --context release-ci-gate \
        "CI gate skipped (RELEASE_SKIP_CI_GATE=1): nothing checked that ${REVISION:0:12} passed CI."
else
    CI_URL="$(python3 "${SCRIPT_DIR}/ci_gate.py" "${REVISION}" | tail -n 1)"
    CI_LINE="passed: ${CI_URL}"
fi

echo "--- :package: PyPI"
for project in vllm-torchtpu-core vllm-torchtpu; do
    check_not_published "${project}" "${VERSION}"
done

buildkite-agent meta-data set release-version "${VERSION}"
buildkite-agent meta-data set release-revision "${REVISION}"
PRE="no"
is_prerelease "${VERSION}" && PRE="yes"
buildkite-agent meta-data set release-prerelease "${PRE}"
buildkite-agent annotate --style info --context release-plan <<EOF
**vllm-torchtpu ${VERSION}** from \`${BUILDKITE_BRANCH}\` at \`${REVISION:0:12}\` (pre-release: ${PRE})

- CI gate: ${CI_LINE}
- Builds the ci, dev and prod images (staged in GAR) and both wheels, then waits for approval before anything reaches Docker Hub or PyPI.
EOF
