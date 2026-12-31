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
# <dir>/latest.json for Milestone 3's selector. latest.json never moves back
# to an older commit (a retried old Nightly), as promote_nightly_images.sh
# keeps lkg.
#
# bootstrap.py adds the step that runs this after the steps that record, and
# makes it soft_fail: an exit status other than 0 shows the problem on the
# build without failing it. See .buildkite/README.md ("Publishing the map
# from a Nightly").
set -uo pipefail

# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/../../release/lib.sh"

out=diff_aware_map.json
work="$(mktemp -d)" || exit 1
trap 'rm -rf "${work:?}"' EXIT

# Each gcloud call and this script's own git fetches get a time limit, so a
# hung one fails this step well inside its own timeout instead of holding up
# the build. (commit_order's fetch of an unknown latest.json commit, in
# release/lib.sh, has none; the 25-minute timeout bootstrap.py runs this
# script under still bounds it, before the step's 30-minute timeout.)
limited() { timeout 300 "$@"; }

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
  if ! limited gcloud storage cp "$out" "$dest/$commit.json"; then
    echo "ERROR: could not publish the map to $dest" >&2
    exit 1
  fi
  echo "Published $dest/$commit.json"
  # latest.json names only commits on main: a build made by hand with branch
  # main and some other commit still publishes <commit>.json above, but never
  # moves latest.json to code that did not land. A shallow checkout is made
  # whole first (as commit_order does), or the history between HEAD and
  # main's tip may be missing and HEAD look like it is not on main. That fetch
  # takes the whole history, so it gets 15 minutes.
  if [ "$(git rev-parse --is-shallow-repository)" = true ] \
    && ! timeout 900 git fetch --quiet --unshallow origin; then
    echo "ERROR: could not unshallow the checkout to check $commit is on main" >&2
    exit 1
  fi
  if ! limited git fetch --quiet origin main; then
    echo "ERROR: could not fetch main to check that $commit is on it" >&2
    exit 1
  fi
  on_main=0
  git merge-base --is-ancestor "$commit" FETCH_HEAD || on_main=$?
  if [ "$on_main" -eq 1 ]; then
    echo "Not moving latest.json: $commit is not on main"
    exit "$status"
  elif [ "$on_main" -ne 0 ]; then
    echo "ERROR: could not check that $commit is on main" >&2
    exit 1
  fi
  # The commit latest.json names now: none only when there is no latest.json
  # yet. Any other failure to read or parse it stops here, as image_label does
  # for lkg, so a failed read can never move latest.json back.
  err="$work/cat.err"
  if raw="$(limited gcloud storage cat "$dest/latest.json" 2>"$err")"; then
    latest="$(printf '%s' "$raw" \
      | python3 -c 'import json, sys; print(json.load(sys.stdin)["commit"])' \
        2>/dev/null)" || latest=""
    if [ -z "$latest" ]; then
      echo "ERROR: $dest/latest.json names no commit" >&2
      exit 1
    fi
  elif grep -qiE "matched no objects|no urls matched|no such object|httperror 404" \
    "$err"; then
    latest=""
  else
    cat "$err" >&2
    echo "ERROR: could not read $dest/latest.json" >&2
    exit 1
  fi
  if ! order="$(commit_order "$commit" "$latest")"; then
    echo "ERROR: could not order $commit against latest.json's $latest" >&2
    exit 1
  fi
  if [ "$order" = older ]; then
    echo "Not moving latest.json: it already names the newer $latest"
  elif limited gcloud storage cp "$out" "$dest/latest.json"; then
    echo "Published $dest/latest.json"
  else
    echo "ERROR: could not publish the map to $dest/latest.json" >&2
    status=1
  fi
fi
exit "$status"
