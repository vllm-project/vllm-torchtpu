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

# Builds and publishes vllm-torchtpu-dev-experimental on top of the nightly
# vllm-torchtpu-dev image, pushing ONLY to Google Artifact Registry (GAR) and
# never to public Docker Hub.

set -euo pipefail

REGISTRY="${NIGHTLY_REGISTRY:-us-central1-docker.pkg.dev/cloud-ullm-inference-ci-cd/vllm-torchtpu}"
if [[ "${REGISTRY}" != *.pkg.dev/* ]]; then
  echo "ERROR: NIGHTLY_REGISTRY must be a GAR (*.pkg.dev/*) registry, got '${REGISTRY}'." >&2
  exit 1
fi

if [[ -z "${DATE_TAG:-}" ]]; then
  if [[ -n "${BUILDKITE:-}" ]]; then
    DATE_TAG="$(buildkite-agent meta-data get nightly_date_tag)"
  else
    DATE_TAG="nightly-$(date +%Y%m%d)"
  fi
fi
LATEST_TAG="latest"

BASE_IMAGE="${BASE_IMAGE:-${REGISTRY}/vllm-torchtpu-dev:${DATE_TAG}}"
EXP_DATE_IMAGE="${REGISTRY}/vllm-torchtpu-dev-experimental:${DATE_TAG}"
EXP_LATEST_IMAGE="${REGISTRY}/vllm-torchtpu-dev-experimental:${LATEST_TAG}"

RVLLM_GCS_URL="${EXPERIMENTAL_RVLLM_URL:-gs://tpu-commons-ci/rvllm/releases/latest}"
RVLLM_GCS_URL="${RVLLM_GCS_URL%/}"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR:?}"' EXIT

echo "--- Fetching experimental rvllm binary from ${RVLLM_GCS_URL}"
gcloud storage cp "${RVLLM_GCS_URL}/metadata.json" "${WORK_DIR}/metadata.json"
gcloud storage cp "${RVLLM_GCS_URL}/rvllm" "${WORK_DIR}/rvllm"
SHA="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha256"])' "${WORK_DIR}/metadata.json")"
echo "${SHA}  ${WORK_DIR}/rvllm" | sha256sum -c -
chmod 0755 "${WORK_DIR}/rvllm"

cat > "${WORK_DIR}/Dockerfile" << 'EOF'
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG RVLLM_SHA256
LABEL org.vllm.rvllm.sha256="${RVLLM_SHA256}"
COPY rvllm /usr/local/bin/rvllm
RUN /usr/local/bin/rvllm --version
EOF

echo "--- :docker: Building ${EXP_DATE_IMAGE} from ${BASE_IMAGE}"
DOCKER_BUILDKIT=1 docker build \
  --build-arg BASE_IMAGE="${BASE_IMAGE}" \
  --build-arg RVLLM_SHA256="${SHA}" \
  -t "${EXP_DATE_IMAGE}" \
  -f "${WORK_DIR}/Dockerfile" \
  "${WORK_DIR}"
docker tag "${EXP_DATE_IMAGE}" "${EXP_LATEST_IMAGE}"

echo "--- :docker: Pushing ${EXP_DATE_IMAGE} and ${EXP_LATEST_IMAGE} to GAR"
docker push "${EXP_DATE_IMAGE}"
docker push "${EXP_LATEST_IMAGE}"

echo "--- Cleaning up local experimental image tags"
docker rmi "${EXP_DATE_IMAGE}" "${EXP_LATEST_IMAGE}" || true
