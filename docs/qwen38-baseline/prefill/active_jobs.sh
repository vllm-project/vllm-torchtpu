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

# active_jobs.sh [LABEL]: the active cdk jobs (state not Complete or Deleted) of one account, one per line:
#   LABEL JOB RECIPE STATE STATUS CREATED CLUSTER   (an empty field prints as "-", so the columns never shift).
# The account: Q38PB_CDK_ENV (environment assignments put before cdk, e.g. CDK_AS=<user>; inherited CDK_AS and
# CDK_PROFILE are dropped first) and Q38PB_CDK_USER (passed as -u: cdk job list shows only the local user's jobs
# otherwise). Q38PB_CDK (default cdk) and Q38PB_CDK_FLAGS (extra flags after the subcommand) as in launch.sh.
# LABEL defaults to "me".
# Exits 1 when the listing fails (launch.sh then refuses to launch).
set -u
LABEL=${1:-me}
CDK=${Q38PB_CDK:-cdk}
read -r -a CDK_ENV <<< "${Q38PB_CDK_ENV:-}"
read -r -a FLAGS <<< "${Q38PB_CDK_FLAGS:-}"
U=(); [ -n "${Q38PB_CDK_USER:-}" ] && U=(-u "$Q38PB_CDK_USER")
env -u CDK_PROFILE -u CDK_AS "${CDK_ENV[@]}" "$CDK" job list "${FLAGS[@]}" "${U[@]}" -A -n 100 -o json 2>/dev/null \
  | python3 -I -c '
import json, sys
label = sys.argv[1]
for j in json.load(sys.stdin):
    if j.get("active"):
        keys = ("id", "recipe", "state", "job_status", "create_time", "cluster")
        print(label, *[str(j.get(k) or "-").replace(" ", "_") for k in keys])
' "$LABEL" || { echo "active_jobs.sh: job list failed for $LABEL" >&2; exit 1; }
