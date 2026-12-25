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

# Builds diff-aware selection's step -> code map from this build's recordings
# (build_map.py) and publishes it: as the build artifact diff_aware_map.json,
# and, when DIFF_AWARE_MAP_GCS_DIR is set, as <dir>/<commit>.json and
# <dir>/latest.json for Milestone 3's selector.
#
# bootstrap.py adds the step that runs this after the steps that record, and
# makes it soft_fail: an exit status other than 0 shows the problem on the
# build without failing it. See .buildkite/README.md ("Recording which code
# each step runs").
set -uo pipefail

out=diff_aware_map.json
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

commit="$(git rev-parse HEAD 2>/dev/null || true)"
if [ -z "$commit" ]; then
  echo "ERROR: could not resolve the commit this build checked out" >&2
  exit 1
fi

echo "--- :arrow_down: Downloading the diff-aware recordings"
if ! buildkite-agent artifact download "diff_aware_recordings/**/*" "$work"; then
  echo "ERROR: could not download the diff-aware recordings" >&2
  exit 1
fi

echo "--- :world_map: Building the step -> code map at $commit"
if ! python3 .buildkite/scripts/diff_aware/build_map.py "$work" \
  --commit "$commit" --outcomes-from-agent --out "$out"; then
  echo "ERROR: could not build the step -> code map" >&2
  exit 1
fi

status=0
if ! buildkite-agent artifact upload "$out"; then
  echo "ERROR: could not upload $out as a build artifact" >&2
  status=1
fi

if [ -n "${DIFF_AWARE_MAP_GCS_DIR:-}" ]; then
  dest="${DIFF_AWARE_MAP_GCS_DIR%/}"
  echo "--- :gcloud: Publishing to $dest"
  # latest.json moves only once this commit's copy is in place.
  if gcloud storage cp "$out" "$dest/$commit.json" \
    && gcloud storage cp "$out" "$dest/latest.json"; then
    echo "Published $dest/$commit.json and $dest/latest.json"
  else
    echo "ERROR: could not publish the map to $dest" >&2
    status=1
  fi
fi
exit "$status"
