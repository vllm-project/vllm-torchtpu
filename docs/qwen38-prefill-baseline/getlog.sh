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

# getlog.sh JOB HOSTIDX OUTFILE: the container log of one server pod (host HOSTIDX; 0 holds the RESULT lines) of a
# q38pb-prefill job, into OUTFILE. The account and cdk command: Q38PB_CDK_ENV, Q38PB_CDK, Q38PB_CDK_FLAGS as in
# launch.sh. After the job ends, `cdk job sync-outputs JOB` also fetches every host's logs and run files.
set -u
J=$1; I=$2; O=$3
read -r -a CDK_ENV <<< "${Q38PB_CDK_ENV:-}"
read -r -a FLAGS <<< "${Q38PB_CDK_FLAGS:-}"
CDK=(env -u CDK_PROFILE -u CDK_AS "${CDK_ENV[@]}" "${Q38PB_CDK:-cdk}")
P=$(timeout 60 "${CDK[@]}" job desc "${FLAGS[@]}" "$J" 2>/dev/null </dev/null \
  | grep -oE "name: $J-server-$I-0-[a-z0-9]+" | tail -1 | awk '{print $2}')
[ -n "$P" ] || { echo "no pod $I"; exit 1; }
timeout 120 "${CDK[@]}" job log "${FLAGS[@]}" "$J" -p "$P" -c server </dev/null > "$O.tmp" 2>&1 && mv "$O.tmp" "$O"
