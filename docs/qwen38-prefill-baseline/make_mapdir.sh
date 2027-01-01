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

# make_mapdir.sh [--commit C] [--repo CLONE] [--wheel-dir DIR] [--hf-dir DIR] OUT_DIR
#
# Builds the map-dir of a q38pb-prefill job (cdk job create --map-dir OUT_DIR:server:/root/inputs):
#   overlay/src-q38pf-<commit>.tgz   git archive <commit> src | gzip -n (the tree the servers run)
#   tools/                           this directory's tools/ plus expected_ovdiff.main.txt, the overlay
#                                    gate's list: the src/vllm_torchtpu files the commit changes against
#                                    main 33c2fc151, whose CI image the job runs
#   model/dummy-92L-{nvfp4,fp8}.tgz  models/<name>/config.json (as measured: without its final newline) plus
#                                    the tokenizer files of nvidia/Qwen3.8-2.4T-A95B-NVFP4 (Hugging Face,
#                                    public), all sha256-checked
#   wheel/                           torch_tpu 0.3.0.dev20261231200816 and libtpu 0.0.56.dev20261231
#                                    (cp312), sha256-checked
# --commit (default 430ba8770, the code the presets run): a commit whose src/ equals 430ba8770's
#   apart from models/qwen3_5/README.md (any later commit of yinlin/q38-max-baseline) archives 430ba8770
#   itself, so every such commit gives the same overlay and the presets find it; another tree gets its own
#   name and runs with q38pb-prefill or launch.sh only.
# --repo CLONE (default $Q38PB_REPO, else the clone holding this script): the vllm-torchtpu clone to read; it
#   needs the commit and main 33c2fc151 (git fetch origin main yinlin/q38-max-baseline).
# --wheel-dir DIR: take the two wheels from DIR (same file names) instead of downloading them. libtpu comes
#   from the public nightly bucket; torch_tpu from the torch_tpu Artifact Registry, which needs a Google
#   login (gcloud auth print-access-token) and keeps nightlies only for a while (README.md says where the
#   dashboard jobs' copies are).
# --hf-dir DIR: take tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json
#   from DIR instead of Hugging Face.
# Needs git, curl, python3, tar, gzip and sha256sum. Reads the clone; writes OUT_DIR only (about 285 MB).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MEASURED=430ba877060254ed3e9e42d1dec90bec96c2ea2d
IMAGE_SRC=33c2fc1513ebc06d4734fcb8106272583f70652c
HF_REPO=nvidia/Qwen3.8-2.4T-A95B-NVFP4
HF_REV=74eb734297318ecf7c48016a4ac8ce1b47cc74a9
# Tokenizer files of the dummy checkpoints (both formats share them): name and sha256.
HF_FILES="tokenizer.json:06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523
tokenizer_config.json:e5d078b00e6c1223b32444db8c1001dc71d86ceef8ee706b5bf084c3a43a1f9c
chat_template.jinja:c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041
generation_config.json:d0dbf670c6a372817b2ff92d5d47e3130d35de9c3a7164ba455fd7a88255b362"
# The dummy configs as the dashboard jobs ran them (the committed copies add a final newline).
CONFIG_SHA="dummy-92L-nvfp4:8d3892b8904edc6947b5b6a7f72c9a6e210e72bb3f171c3619b065225c1b9f98
dummy-92L-fp8:1124922f7a09b73e5d5f7ddf5fdc119fcf2a4bb2f95c9ae79104b2551f62175a"
LIBTPU=libtpu-0.0.56.dev20261231-cp312-abi3-manylinux_2_31_x86_64.whl
LIBTPU_SHA=b5cb2517adb510352a8ef7b4442af2cd827b265f7f341bb0c5b4147361fafa67
LIBTPU_URL=https://storage.googleapis.com/libtpu-nightly-releases/wheels/libtpu/$LIBTPU
TT=torch_tpu-0.3.0.dev20261231200816-cp312-cp312-manylinux_2_31_x86_64.whl
TT_SHA=74573f505d77f2e243a687a087295dcb78eb218ec489599d814631e39e72a981
TT_URL=https://us-python.pkg.dev/ml-oss-artifacts-transient/torch-tpu-virtual-registry/torch-tpu/$TT

COMMIT=$MEASURED; WHEEL_DIR=""; HF_DIR=""; REPO=${Q38PB_REPO:-}
while [ $# -gt 0 ]; do
  case "$1" in
    --commit) COMMIT=$2; shift 2 ;;
    --wheel-dir) WHEEL_DIR=$2; shift 2 ;;
    --hf-dir) HF_DIR=$2; shift 2 ;;
    --repo) REPO=$2; shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# = 1 ] || { sed -n '16,40p' "$0" >&2; exit 2; }
OUT=$1
REPO=${REPO:-$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || true)}
if [ -z "$REPO" ] || ! git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  echo "make_mapdir.sh reads a vllm-torchtpu clone: run this copy from one, or pass --repo <clone>" >&2; exit 1
fi
G=(git -C "$REPO" -c core.fsmonitor=false)
"${G[@]}" cat-file -e "$IMAGE_SRC^{commit}" 2>/dev/null \
  || { echo "main $IMAGE_SRC is not in $REPO: git fetch origin main" >&2; exit 1; }
C=$("${G[@]}" rev-parse --verify --quiet "$COMMIT^{commit}") \
  || { echo "$COMMIT is not in $REPO: git fetch origin yinlin/q38-max-baseline" >&2; exit 1; }
if "${G[@]}" cat-file -e "$MEASURED^{commit}" 2>/dev/null \
    && "${G[@]}" diff --quiet "$MEASURED" "$C" -- src ':(exclude)src/vllm_torchtpu/models/qwen3_5/README.md'; then
  [ "$C" = "$MEASURED" ] || echo "src/ of ${C:0:9} is the measured code: archiving ${MEASURED:0:9}"
  C=$MEASURED
else
  echo "NOTE: ${C:0:9} is not the measured tree; the presets expect src-q38pf-${MEASURED:0:9}.tgz, so run" \
    "this one with q38pb-prefill (OVERLAY=/root/inputs/overlay/src-q38pf-${C:0:9}.tgz) or launch.sh"
fi
check() {  # check FILE SHA256
  local got
  got=$(sha256sum "$1" | cut -d' ' -f1)
  [ "$got" = "$2" ] || { echo "sha256 of $1 is $got, want $2" >&2; return 1; }
}
mkdir -p "$OUT"/{overlay,tools,model,wheel}
OUT=$(cd "$OUT" && pwd)
# Tools, then the overlay and the gate list (the map-dir's copy of mk_expected_ovdiff.sh writes both).
find "$HERE/tools" -maxdepth 1 -type f ! -name '*.pyc' -exec cp {} "$OUT/tools/" \;
bash "$OUT/tools/mk_expected_ovdiff.sh" --repo "$REPO" --overlay "$IMAGE_SRC" "$C"
# Models: the committed configs plus the tokenizer files.
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/hf"
while IFS=: read -r f sha; do
  if [ -n "$HF_DIR" ]; then cp "$HF_DIR/$f" "$T/hf/$f"
  else curl -fsSL --retry 3 -o "$T/hf/$f" "https://huggingface.co/$HF_REPO/resolve/$HF_REV/$f"; fi
  check "$T/hf/$f" "$sha"
done <<< "$HF_FILES"
while IFS=: read -r m sha; do
  mkdir -p "$T/m/$m"
  cp "$T/hf/"* "$T/m/$m/"
  printf '%s' "$(cat "$HERE/models/$m/config.json")" > "$T/m/$m/config.json"
  check "$T/m/$m/config.json" "$sha"
  tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C "$T/m" -cf - "$m" | gzip -n > "$OUT/model/$m.tgz"
done <<< "$CONFIG_SHA"
# Wheels.
for w in "$LIBTPU:$LIBTPU_SHA:$LIBTPU_URL" "$TT:$TT_SHA:$TT_URL"; do
  name=${w%%:*}; rest=${w#*:}; sha=${rest%%:*}; url=${rest#*:}
  if [ -f "$OUT/wheel/$name" ] && check "$OUT/wheel/$name" "$sha" 2>/dev/null; then continue; fi
  if [ -n "$WHEEL_DIR" ]; then
    cp "$WHEEL_DIR/$name" "$OUT/wheel/$name"
  elif [ "$name" = "$TT" ]; then
    tok=$(gcloud auth print-access-token 2>/dev/null) \
      || { echo "torch_tpu: no gcloud login; download $url with a Google login, or pass --wheel-dir" >&2; exit 1; }
    curl -fsSL --retry 3 -u "oauth2accesstoken:$tok" -o "$OUT/wheel/$name" "$url" \
      || { echo "torch_tpu: download failed (the registry drops old nightlies): $url; pass --wheel-dir" \
        "(README.md: the dashboard jobs' stored map-dirs hold both wheels)" >&2; exit 1; }
  else
    curl -fsSL --retry 3 -o "$OUT/wheel/$name" "$url"
  fi
  check "$OUT/wheel/$name" "$sha"
done
echo "map-dir $OUT: $(du -sh "$OUT" | cut -f1)"
( cd "$OUT" && find . -type f -printf '%10s %p\n' | sort -k2 )
echo "overlay sha256 $(sha256sum "$OUT/overlay/src-q38pf-${C:0:9}.tgz" | cut -d' ' -f1)"
