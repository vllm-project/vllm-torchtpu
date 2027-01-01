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

# watch.sh JOB TAG: poll host 0's log every 90 s into $Q38PB_LOGS/TAG-h0.log (default ./logs), print new key lines,
# and EXIT on the first event that needs attention (fatal / boot failure / placement failure / skipped arm / stop
# timeout / abort / gate failure / arm ready / all done / job end). ARM_REORDER (an arm restarted in another node
# order) and BOOT_STOPPED (its first boot stopped) are shown, not events: its ARM_READY follows. STOP=<regex>
# overrides the events. The account and cdk command: Q38PB_CDK_ENV, Q38PB_CDK, Q38PB_CDK_FLAGS as in launch.sh.
J=$1; T=$2; HERE=$(cd "$(dirname "$0")" && pwd); D=${Q38PB_LOGS:-$PWD/logs}; S=$D/$T-seen
mkdir -p "$D" && touch "$S"
RE='BOOT |VERSIONS|NIGHTLY_FINGERPRINT|OVGATE|PLAN_ERROR|FATAL|SERVE_START|LAYERS_OVERRIDE|ARM_READY|ARM_BOOT_FAILED'
RE+='|ARM_ABORTED|ARM_GATE_FAIL|ARM_REORDER|BOOT_STOPPED|ARM_PLACEMENT_FAIL|ARM_SKIPPED|PLACEMENT_CHECK|STOP_TIMEOUT'
RE+='|SERVER_EXITED|GATE_FAIL|RESULT |ARM_SUMMARY|FLAGS|ALL_STOPPED|ALL_ARMS_DONE|Traceback|RESOURCE_EXHAUSTED'
STOP=${STOP:-'FATAL|PLAN_ERROR|ARM_BOOT_FAILED|ARM_PLACEMENT_FAIL|ARM_SKIPPED|STOP_TIMEOUT|ARM_ABORTED|ARM_GATE_FAIL|SERVER_EXITED|ARM_READY|ALL_ARMS_DONE|RESOURCE_EXHAUSTED'}
read -r -a CDK_ENV <<< "${Q38PB_CDK_ENV:-}"
read -r -a FLAGS <<< "${Q38PB_CDK_FLAGS:-}"
CDK=(env -u CDK_PROFILE -u CDK_AS "${CDK_ENV[@]}" "${Q38PB_CDK:-cdk}")
while true; do
  "$HERE/getlog.sh" "$J" 0 "$D/$T-h0.log" >/dev/null 2>&1
  if [ -f "$D/$T-h0.log" ]; then
    # Full lines: an 8-stage RESULT line is longer than any terminal; mk_points.py and frontier.py want them whole.
    grep -aE "$RE" "$D/$T-h0.log" | grep -av tpu_pjrt_client > "$D/$T-cur"
    NEW=$(comm -13 <(sort "$S") <(sort "$D/$T-cur"))
    if [ -n "$NEW" ]; then
      echo "$NEW" | sort -t']' -k1,1 | head -60 | cut -c1-500
      sort -u "$D/$T-cur" "$S" -o "$S"
      if echo "$NEW" | grep -qE "$STOP"; then
        echo "WATCH_EVENT $(echo "$NEW" | grep -oE "$STOP" | sort -u | tr '\n' ' ')"; exit 0
      fi
    fi
  fi
  st=$(timeout 60 "${CDK[@]}" job desc "${FLAGS[@]}" "$J" 2>/dev/null </dev/null | grep -m1 "job_status:" | awk '{print $2}')
  case "$st" in Succeeded|Failed|Deleted|Cancelled|Error) echo "WATCH_END job_status=$st"; exit 0 ;; esac
  sleep 90
done
