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
    _diff_aware_list_upload \
      || echo "WARNING: could not list the diff-aware recordings to upload" >&2
    buildkite-agent artifact upload "$diff_aware_upload/**/*" \
      || echo "WARNING: could not upload the diff-aware recordings" >&2
  fi
}

# Before each upload, list the files in the recording folder in a manifest of
# their own, named by this job's retry: build_map.py reads a folder with no
# manifest, one where a listed file never arrived, or one with recordings from
# a retry that left no manifest, as an upload that stopped part-way. Every
# upload (a retried job, a pod's SIGTERM trap) adds its own. Empty files other
# than recordings (such as pytest.installed) are not listed: they hold no
# record to lose, and an upload that skipped them must not read as incomplete.
# An empty fn.*.txt is listed: it is a process the recorder failed in, and
# losing it must not hide that. An empty folder gets no manifest, as it
# uploads nothing.
_diff_aware_list_upload() {
  local dir="${FNREC_OUT:-}" names="" files=0 manifest f
  [ -n "$dir" ] && [ -d "$dir" ] || return 0
  for f in "$dir"/*; do
    [ -f "$f" ] || continue
    case "${f##*/}" in manifest.*) continue ;; esac
    files=1
    if [ ! -s "$f" ]; then
      case "${f##*/}" in fn.*) ;; *) continue ;; esac
    fi
    names+="${f##*/}"$'\n'
  done
  [ "$files" = 1 ] || return 0
  manifest="$dir/manifest.${BUILDKITE_RETRY_COUNT:-0}.${HOSTNAME:-host}.$$.$RANDOM$RANDOM.txt"
  if ! { printf '%s' "$names" >"$manifest.tmp" && mv "$manifest.tmp" "$manifest"; }; then
    rm -f "$manifest.tmp"
    return 1
  fi
}

# diff_aware_run <command> [args...]: run the command while recording and
# return its exit code, for the multi-pod scripts. It runs in the background so
# a SIGTERM (JobSet tearing a peer pod down once the head succeeds) runs the
# trap at once. fnrec writes each record as it happens, so the trap only
# uploads; Kubernetes then kills the rest of the pod. The trap is installed
# before the command starts and cleared as soon as it ends. Without job
# control, bash starts a background command with SIGINT and SIGQUIT ignored,
# so the subshell restores them first.
diff_aware_run() {
  local rc=0
  trap _diff_aware_on_term TERM
  (
    trap - INT QUIT
    "$@"
  ) &
  wait "$!" || rc=$?
  trap - TERM
  return "$rc"
}

# shellcheck disable=SC2317  # invoked via the TERM trap
_diff_aware_on_term() {
  trap - TERM
  diff_aware_upload_recordings
  exit 143
}
