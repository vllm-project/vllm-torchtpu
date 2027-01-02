#!/bin/bash
# Copyright 2027 Google LLC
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

# make_mapdir.sh [COMMIT] OUT_DIR
#
# Builds the map dir of q38-decode-nvfp4 and q38-decode-fp8 (--map-dir OUT_DIR:server:/root/inputs):
#   model/, debs/, wheels/, prompts/  dummy model directories, FP8 tokenizer, numactl .debs, libtpu wheel and MMLU
#                                     prompts, from the map dir cdk archived with the baseline job (ARCHIVE)
#   placement-ep64-q38fp8.json        COMMIT's docs/qwen38-baseline/decode/placements/ copy
#   overlays/overlay-$OV.tgz          src/vllm_torchtpu of SRC, and docs/qwen38-baseline/decode of COMMIT at
#                                     docs/native-vllm-decode-20261030 (the path q38-decode.sh reads in the job)
# COMMIT defaults to HEAD. SRC (environment) defaults to 35fa2fb85, the code the README rows ran. OV (environment,
# default q38-branch) names the overlay; another name also needs OV=<name> on the cdk command line. Needs git, gcloud with read access to gs://cloud-devkit, tar, gzip and sha256sum.
set -euo pipefail

ARCHIVE=gs://cloud-devkit/jobs/j-178b083a-3af1-431e-8d3c/mapped-dirs/00-rb-e2e-fp8-map.tar.gz
ARCHIVE_SHA256=5cc9385a200997dd6f8084344795434189b61368e912193da556553d3f3c762e
WHEEL=libtpu-0.0.56.dev20261229-cp312-abi3-manylinux_2_31_x86_64.whl
MEMBERS=(model/dummy-92L-nvfp4 model/dummy-92L-fp8 model/fp8-tokenizer debs "wheels/$WHEEL" prompts)
BUNDLE=docs/qwen38-baseline/decode
OV_BUNDLE=docs/native-vllm-decode-20261030

case $# in
  1) COMMIT=HEAD OUT=$1 ;;
  2) COMMIT=$1 OUT=$2 ;;
  *) echo "usage: [OV=<name>] $0 [COMMIT] OUT_DIR" >&2; exit 2 ;;
esac
OV=${OV:-q38-branch}
case "$OV" in
  '' | *[!A-Za-z0-9._-]*) echo "OV must be a name of letters, digits, '.', '_' or '-', got '$OV'" >&2; exit 2 ;;
esac

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
SHA=$(git -C "$REPO" rev-parse --verify "$COMMIT^{commit}")
SRC_SHA=$(git -C "$REPO" rev-parse --verify "${SRC:-35fa2fb85}^{commit}")
SHORT=$(git -C "$REPO" rev-parse --short=9 "$SHA")
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

# The archived map dir: only the members the presets read.
gcloud storage cp "$ARCHIVE" "$T/map.tar.gz"
got=$(sha256sum "$T/map.tar.gz" | cut -d' ' -f1)
if [ "$got" != "$ARCHIVE_SHA256" ]; then
  echo "sha256 of $ARCHIVE is $got, want $ARCHIVE_SHA256" >&2
  exit 1
fi
mkdir -p "$OUT/overlays"
OUT=$(cd "$OUT" && pwd)
tar --no-same-owner -xzf "$T/map.tar.gz" -C "$OUT" "${MEMBERS[@]}"

# The expert placement of the real-weight arms.
git -C "$REPO" show "$SHA:$BUNDLE/placements/placement-ep64-q38fp8.json" > "$OUT/placement-ep64-q38fp8.json"

# The overlay: what the job copies over the image's vllm_torchtpu package, and the harness it runs. Modes, owners,
# order and times are fixed, so the same commit gives the same bytes under any umask.
mkdir -p "$T/ov"
git -C "$REPO" archive "$SRC_SHA" src/vllm_torchtpu | tar -xf - -C "$T/ov"
git -C "$REPO" archive --prefix="$OV_BUNDLE/" "$SHA:$BUNDLE" | tar -xf - -C "$T/ov"
find "$T/ov" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "src=$SRC_SHA docs=branch-$SHORT" > "$T/ov/OVERLAY_VERSION"
mtime=$(git -C "$REPO" log -1 --format=%ct "$SHA")
tar --sort=name --mode=u=rwX,go=rX --owner=0 --group=0 --numeric-owner --mtime="@$mtime" -C "$T/ov" -cf - . \
  | gzip -n > "$OUT/overlays/overlay-$OV.tgz"

echo "sha256 size path (map dir $OUT)"
(
  cd "$OUT"
  find . -type f | sort | while read -r f; do
    echo "$(sha256sum "$f" | cut -d' ' -f1) $(stat -c %s "$f") ${f#./}"
  done
)
echo "overlays/overlay-$OV.tgz: $(cat "$T/ov/OVERLAY_VERSION"); map dir $(du -sh "$OUT" | cut -f1)"
