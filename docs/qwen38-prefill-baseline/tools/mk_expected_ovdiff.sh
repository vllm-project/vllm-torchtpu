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
# mk_expected_ovdiff.sh [--stack main|b78] [--overlay] [-o OUT] [--repo REPO] BASE HEAD
# Writes the overlay gate's expected list for q38pb-prefill: the files under src/vllm_torchtpu that HEAD changes
# relative to BASE (`git diff --no-renames --name-status BASE HEAD -- src/vllm_torchtpu`), where BASE is the commit
# of the stack's CI image and HEAD the tree the overlay carries. Default OUT (next to this script):
# expected_ovdiff.main.txt for --stack main (default), expected_ovdiff.txt for --stack b78.
# --overlay also writes the overlay, ../overlay/src-q38pf-<HEAD>.tgz (main) or src-q38pb-<HEAD>.tgz (b78) =
# `git archive HEAD src | gzip -n` (reproducible), removes the stack's older overlays there (launch.sh takes exactly
# one per stack) and prints its sha256. Read-only on REPO (default: the git checkout holding this script; a copy
# outside one, e.g. in a map-dir, needs --repo): diff and archive only.
set -eu
STACK=main; OVL=0; OUT=""; REPO=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stack) STACK=$2; shift 2 ;;
    --overlay) OVL=1; shift ;;
    -o) OUT=$2; shift 2 ;;
    --repo) REPO=$2; shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# = 2 ] || { sed -n '15,24p' "$0" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null)}
[ -n "$REPO" ] || { echo "this copy is not in a git checkout: pass --repo <vllm-torchtpu checkout>" >&2; exit 2; }
case "$STACK" in
  main) NAME=expected_ovdiff.main.txt; PREFIX=src-q38pf; RECIPE_BASE=33c2fc1513ebc06d4734fcb8106272583f70652c ;;
  b78) NAME=expected_ovdiff.txt; PREFIX=src-q38pb; RECIPE_BASE=c67527fd8a74dd3f00ff52aec49163d15247badc ;;
  *) echo "--stack main or b78" >&2; exit 2 ;;
esac
G=(git -C "$REPO" -c core.fsmonitor=false)
BASE=$("${G[@]}" rev-parse --verify "$1^{commit}"); HEAD_SHA=$("${G[@]}" rev-parse --verify "$2^{commit}")
OUT=${OUT:-$HERE/$NAME}
"${G[@]}" diff --no-renames --name-status "$BASE" "$HEAD_SHA" -- src/vllm_torchtpu > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
echo "wrote $OUT: $(grep -c . "$OUT" || true) files ($(cut -c1 "$OUT" | sort | uniq -c | tr -s ' ' | tr '\n' ' ')) = $BASE..$HEAD_SHA"
"${G[@]}" merge-base --is-ancestor "$BASE" "$HEAD_SHA" || echo "NOTE: $BASE is not an ancestor of $HEAD_SHA"
# The overlay carries src/ only: HEAD must sit on BASE's main and keep its dependency pins, or the tree runs on an
# image whose packages it was not written for (the gate compares src/ only).
MB=$("${G[@]}" merge-base "$HEAD_SHA" origin/main 2>/dev/null || true)
[ -z "$MB" ] || [ "$MB" = "$BASE" ] || echo "WARN: HEAD's merge-base with origin/main is ${MB:0:9}, not BASE ${BASE:0:9}: HEAD sits on another main than the image (rebuild the overlay on the image's commit, or use that commit's CI image)"
PINS=$("${G[@]}" diff "$BASE" "$HEAD_SHA" -- pyproject.toml requirements | grep -E '^[+-][^+-]' | grep -iE 'torch|jax|libtpu|vllm' | head -6 | tr '\n' ' ')
[ -z "$PINS" ] || echo "WARN: HEAD changes dependency pins against BASE, which the src-only overlay does not carry: $PINS"
[ "$BASE" = "$RECIPE_BASE" ] || echo "NOTE: the recipe's STACK=$STACK image is $RECIPE_BASE; pass IMAGE_SRC_COMMIT=$BASE (and its CI image) or edit the recipe's stacks table"
if [ "$OVL" = 1 ]; then
  OD=$(cd "$HERE/../overlay" && pwd)
  NEW="$OD/$PREFIX-${HEAD_SHA:0:9}.tgz"
  "${G[@]}" archive "$HEAD_SHA" src | gzip -n > "$NEW.tmp"
  mv "$NEW.tmp" "$NEW"
  for f in "$OD/$PREFIX"-*.tgz; do [ "$f" = "$NEW" ] || { rm -f "$f"; echo "removed older overlay $(basename "$f")"; }; done
  echo "wrote $NEW ($(stat -c %s "$NEW") B, $(tar -tzf "$NEW" | grep -c '^src/vllm_torchtpu/.*[^/]$') files under src/vllm_torchtpu) sha256 $(sha256sum "$NEW" | cut -d' ' -f1)"
fi
