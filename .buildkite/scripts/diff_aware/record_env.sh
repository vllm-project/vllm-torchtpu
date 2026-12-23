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

# Arms the function recorder (fnrec.py) for diff-aware test selection, so a
# CI step records which vllm_torchtpu and tests/ functions it ran, and which
# of their lines.
#
# Sourced, never executed, by the pod program in .buildkite/kubernetes/run.sh,
# from the repo root and before the step's command. Sourcing adds no process:
# the integration scripts kill -9 every process whose command line names
# python or vllm, except themselves and their parent, so a wrapper process
# around the step would be killed and take its recordings with it.
#
# Does nothing unless CI_DIFF_AWARE_RECORD=1. Recordings go under
# diff_aware_recordings/fnrec/<step key>/<parallel job>/, and on success this
# sets diff_aware_upload to that top directory, which the pod program uploads
# after the step. ARTIFACTS_DIR is left alone: some steps read it, and one
# sets it empty on purpose. A pod without buildkite-agent (the prod image)
# could not upload, so it is not recorded. Nothing here may fail the step: a
# failed install warns and the step runs unrecorded.

if [ "${CI_DIFF_AWARE_RECORD:-}" = "1" ]; then
  if ! command -v buildkite-agent >/dev/null 2>&1; then
    echo "WARNING: no buildkite-agent to upload diff-aware recordings;" \
      "running unrecorded" >&2
  else
    _da_top=diff_aware_recordings
    _da_out="$_da_top/fnrec/${BUILDKITE_STEP_KEY:-step}/${BUILDKITE_PARALLEL_JOB:-0}"
    if mkdir -p "$_da_out" && _da_out="$(cd "$_da_out" && pwd)" \
      && _da_root="$(FNREC_PACKAGE=vllm_torchtpu FNREC_OUT="$_da_out" \
        python3 .buildkite/scripts/diff_aware/install.py)" \
      && [ -n "$_da_root" ]; then
      export FNREC_PACKAGE=vllm_torchtpu
      export FNREC_OUT="$_da_out"
      export FNREC_TESTS_ROOT="$PWD/tests"
      export FNREC_ROOT="$_da_root"
      # shellcheck disable=SC2034  # read by run.sh's pod program
      diff_aware_upload="$_da_top"
      echo "Diff-aware recording on: $FNREC_OUT"
    else
      echo "WARNING: could not arm the diff-aware recorder; running unrecorded" >&2
    fi
    unset _da_top _da_out _da_root
  fi
fi
