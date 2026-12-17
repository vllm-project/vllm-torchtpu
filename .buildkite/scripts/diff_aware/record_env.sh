# shellcheck shell=bash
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

# Sourced (never executed) from the repo root by .buildkite/kubernetes/run.sh
# (and by single_host_engine.sh / multihost_entry.sh for multi-pod JobSets) so
# it adds no process; integration scripts kill -9 processes naming python/vllm.
# Set DIFF_AWARE_POD before sourcing to isolate peer pods under a shared step
# key. Nothing here may fail the step, and ARTIFACTS_DIR stays untouched.
# See .buildkite/README.md ("Recording which code each step runs").

if [ "${CI_DIFF_AWARE_RECORD:-}" = "1" ]; then
  if ! command -v buildkite-agent >/dev/null 2>&1; then
    echo "WARNING: no buildkite-agent to upload diff-aware recordings;" \
      "running unrecorded" >&2
  else
    _da_top=diff_aware_recordings
    _da_out="$_da_top/fnrec/${BUILDKITE_STEP_KEY:-step}/${BUILDKITE_PARALLEL_JOB:-0}"
    if [ -n "${DIFF_AWARE_POD:-}" ]; then
      _da_out="$_da_out/$DIFF_AWARE_POD"
    fi
    if mkdir -p "$_da_out" && _da_out="$(cd "$_da_out" && pwd)" \
      && _da_root="$(FNREC_PACKAGE=vllm_torchtpu FNREC_OUT="$_da_out" \
        python3 .buildkite/scripts/diff_aware/install.py)" \
      && [ -n "$_da_root" ]; then
      export FNREC_PACKAGE=vllm_torchtpu
      export FNREC_OUT="$_da_out"
      export FNREC_TESTS_ROOT="$PWD/tests"
      export FNREC_ROOT="$_da_root"
      # shellcheck disable=SC2034  # read by diff_aware_upload_recordings and run.sh
      diff_aware_upload="$_da_top"
      echo "Diff-aware recording on: $FNREC_OUT"
    else
      echo "WARNING: could not arm the diff-aware recorder; running unrecorded" >&2
    fi
    unset _da_top _da_out _da_root
  fi
fi

diff_aware_upload_recordings() {
  if [ -n "${diff_aware_upload:-}" ]; then
    buildkite-agent artifact upload "$diff_aware_upload/**/*" \
      || echo "WARNING: could not upload the diff-aware recordings" >&2
  fi
}

# Wait for a background child with a bounded grace period (default 10s, leaving
# room inside Kubernetes's 30s terminationGracePeriodSeconds to upload).
_diff_aware_wait_child() {
  local child="$1"
  local wait_s="${DIFF_AWARE_TERM_WAIT:-10}"
  (
    sleep "$wait_s"
    kill -KILL "$child" 2>/dev/null || true
  ) >/dev/null 2>&1 &
  local wd=$!
  wait "$child" 2>/dev/null || true
  kill "$wd" 2>/dev/null || true
}

_diff_aware_stop_child() {
  kill -TERM "$1" 2>/dev/null || true
  _diff_aware_wait_child "$1"
}
