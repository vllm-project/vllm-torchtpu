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
# CI step records which vllm_torchtpu and tests/ functions it ran.
#
# Sourced, never executed, by the pod program in .buildkite/kubernetes/run.sh,
# from the repo root and before the step's command. Sourcing adds no process:
# the integration scripts kill -9 every process whose command line names
# python or vllm, except themselves and their parent, so a wrapper process
# around the step would be killed and take its recordings with it.
#
# Does nothing unless CI_DIFF_AWARE_RECORD=1. Recordings go under
# $ARTIFACTS_DIR/fnrec/<step key>/<parallel job>/, which the pod program
# uploads with the step's other artifacts. A failed install warns and leaves
# the step to run unrecorded: recording must never fail a step.

if [ "${CI_DIFF_AWARE_RECORD:-}" = "1" ]; then
  export ARTIFACTS_DIR="${ARTIFACTS_DIR:-diff_aware_artifacts}"
  _da_out="$ARTIFACTS_DIR/fnrec/${BUILDKITE_STEP_KEY:-step}/${BUILDKITE_PARALLEL_JOB:-0}"
  if mkdir -p "$_da_out" && _da_out="$(cd "$_da_out" && pwd)" \
    && FNREC_ROOT="$(FNREC_PACKAGE=vllm_torchtpu FNREC_OUT="$_da_out" \
      python3 .buildkite/scripts/diff_aware/install.py)"; then
    export FNREC_PACKAGE=vllm_torchtpu
    export FNREC_OUT="$_da_out"
    export FNREC_TESTS_ROOT="$PWD/tests"
    export FNREC_ROOT
    echo "Diff-aware recording on: $FNREC_OUT"
  else
    unset FNREC_ROOT
    echo "WARNING: could not arm the diff-aware recorder; running unrecorded" >&2
  fi
  unset _da_out
fi
