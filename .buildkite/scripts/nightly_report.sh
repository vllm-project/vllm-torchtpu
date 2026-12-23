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

# The report a nightly or release-tag build ends with, once its suites have
# run: the support matrix for each TPU generation, committed (with soft-failed
# stages still shown as ❌ Failing); a failure if any non-soft_fail model or
# feature stage failed; and, on a main nightly where every non-soft_fail model
# or feature stage and every nightly tests-lane step passed, the vLLM /
# vllm-torchtpu commit pair recorded as verified.
#
# Only the scheduled nightly pushes: its schedule sets KUBE_OWNS_NIGHTLY=1, and
# a manual or validation build with NIGHTLY=1 leaves it unset so it never
# commits.
set -euo pipefail

SCRIPTS="$(dirname "${BASH_SOURCE[0]}")"
# shellcheck source=/dev/null
source "${SCRIPTS}/../release/lib.sh" # RELEASE_TAG_REGEX
# The key prefix of the nightly tests-lane steps a verified pair needs passed:
# pipeline_tests.yml names no generation in its keys, bootstrap.py puts each
# generation's prefix before them, and a pair needs v7x's. Asked here and not
# where it is used: tests_lane_passed reads the keys through a process
# substitution, where a failure would only shorten the list of steps that must
# have passed.
VERIFIED_KEY_PREFIX="$(python3 "${SCRIPTS}/bootstrap.py" verified-key-prefix)"

meta() {
  buildkite-agent meta-data get "$1" --default "$2"
}

# The keys of file $1's steps a nightly runs: every key but the (PR) steps'
# `_pr` ones, the steps the file skips outright (a non-empty `skip:`), which
# report no `passed` outcome and so would stop every pair being recorded, and
# the `soft_fail: true` steps (experimental model-folder tests), which do not
# hold back a pair.
nightly_keys_in() {
  awk '
    function emit() {
      if (key != "" && !skipped && !soft && key !~ /_pr$/) print key
      key = ""
      skipped = 0
      soft = 0
    }
    /^[ \t]*- (label|group|block|input|trigger|wait)([ \t:]|$)/ { emit() }
    /^[ \t]*key:/ {
      key = $0
      sub(/^[ \t]*key:[ \t]*"?/, "", key)
      sub(/[^A-Za-z0-9_-].*$/, "", key)
    }
    /^[ \t]*soft_fail:[ \t]*true[ \t]*$/ { soft = 1 }
    /^[ \t]*skip:/ {
      value = $0
      sub(/^[ \t]*skip:[ \t]*/, "", value)
      if (value !~ /^(""|'"''"'|false)?[ \t]*$/) skipped = 1
    }
    END { emit() }
  ' "$1"
}

# The keys of every CPU and tests-lane step a nightly runs, the tests lane's
# behind VERIFIED_KEY_PREFIX.
nightly_tests_lane_keys() {
  nightly_keys_in ".buildkite/pipeline_cpu.yml"
  nightly_keys_in ".buildkite/pipeline_tests.yml" \
    | sed "s/^/${VERIFIED_KEY_PREFIX}/"
}

# Every step nightly_tests_lane_keys names passed. Another generation's steps
# carry its own prefix and are not among them, so they do not hold back a
# pair.
# A step the report did not wait for may have no outcome yet, which counts as
# not passed: a nightly test missing from the step's depends_on can stop a pair
# being recorded, never let one through.
tests_lane_passed() {
  local key outcome passed=true
  while IFS= read -r key; do
    outcome=$(buildkite-agent step get outcome --step "${key}" 2>/dev/null || true)
    echo "tests lane ${key}: ${outcome:-no outcome}"
    if [[ "${outcome}" != "passed" ]]; then
      passed=false
    fi
  done < <(nightly_tests_lane_keys)
  [[ "${passed}" == true ]]
}

# Sourced (as test_bootstrap.py does, to call the functions above), stop here.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

if [[ "$(meta stop_support_matrix false)" == "true" ]]; then
  echo "--- 🛑 Uploading the models and features failed: no support matrices"
  exit 1
fi

for tpu in v6e v7x; do
  if [[ "$(meta "run_${tpu:0:2}_matrix" false)" == "true" ]]; then
    TPU_VERSION="${tpu}" bash "${SCRIPTS}/generate_support_matrices.sh"
  else
    echo "--- No ${tpu} test data: no ${tpu} matrix"
  fi
done

owns_nightly=true
if [[ "${KUBE_OWNS_NIGHTLY:-0}" != "1" ]]; then
  owns_nightly=false
  echo "--- Not the scheduled nightly (KUBE_OWNS_NIGHTLY unset): nothing is pushed"
fi
main_nightly=false
if [[ "${NIGHTLY:-0}" == "1" && "${BUILDKITE_BRANCH:-}" == "main" ]]; then
  main_nightly=true
fi
release_tag=false
if [[ "${BUILDKITE_TAG:-}" =~ ${RELEASE_TAG_REGEX} ]]; then
  release_tag=true
fi

if [[ "${owns_nightly}" == true ]] && [[ "${main_nightly}" == true || "${release_tag}" == true ]]; then
  bash "${SCRIPTS}/commit_support_matrices.sh"
fi

matrix_passed=true
bash "${SCRIPTS}/notify_test_results.sh" || matrix_passed=false

if [[ "${owns_nightly}" == true && "${main_nightly}" == true && "${matrix_passed}" == true ]]; then
  echo "--- Checking the tests lane"
  if tests_lane_passed; then
    bash "${SCRIPTS}/commit_verified_commit_hashes.sh"
  else
    echo "Not every nightly tests-lane step passed: no verified commit pair"
  fi
fi

[[ "${matrix_passed}" == true ]]
