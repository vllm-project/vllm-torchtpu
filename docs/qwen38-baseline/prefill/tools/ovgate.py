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
"""Overlay gate: which files under src/vllm_torchtpu the overlay changes relative to the
image, vs the expected list.

Compares IMAGE_ROOT/src/vllm_torchtpu with OVERLAY_ROOT/src/vllm_torchtpu (regular
files; __pycache__ and *.pyc skipped): M = in both, contents differ; A = only in the
overlay; D = only in the image and listed as D in EXPECTED (`git diff --no-renames
--name-status <image commit> <overlay commit> -- src/vllm_torchtpu`). Other files only
in the image are reported, not gated (the overlay directory shadows the image's on
PYTHONPATH). Exit 1 when the observed {status, path} set differs from EXPECTED.

usage: ovgate.py IMAGE_ROOT OVERLAY_ROOT EXPECTED
"""

import filecmp
import os
import sys

SUB = "src/vllm_torchtpu"


def files(root):
    out = set()
    base = os.path.join(root, SUB)
    for d, dirs, names in os.walk(base):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for n in names:
            p = os.path.join(d, n)
            if not n.endswith(".pyc") and os.path.isfile(p):
                out.add(os.path.relpath(p, root))
    return out


def main():
    image, overlay, expected_path = sys.argv[1:4]
    expected = set()
    with open(expected_path) as fh:
        for line in fh:
            if line.strip():
                status, path = line.split(None, 1)
                expected.add((status[0], path.strip()))
    img, ov = files(image), files(overlay)
    if not img:
        print(f"OVGATE FAIL: no files under {image}/{SUB}", flush=True)
        sys.exit(1)
    deleted = {p for s, p in expected if s == "D"}
    observed = {("A", p) for p in ov - img}
    observed |= {
        ("M", p)
        for p in ov & img
        if not filecmp.cmp(
            os.path.join(image, p), os.path.join(overlay, p), shallow=False
        )
    }
    observed |= {("D", p) for p in (img - ov) & deleted}
    image_only = sorted((img - ov) - deleted)
    missing, unexpected = sorted(expected - observed), sorted(observed - expected)
    only = " (" + " ".join(image_only[:20]) + ")" if image_only else ""
    print(
        f"OVGATE image_files={len(img)} overlay_files={len(ov)} "
        f"changed={len(observed)} expected={len(expected)} "
        f"image_only={len(image_only)}{only}",
        flush=True,
    )
    for s, p in sorted(observed):
        print(f"OVGATE {s} {p}", flush=True)
    if missing or unexpected:
        print(
            f"OVGATE FAIL missing={' '.join(s + ':' + p for s, p in missing) or '-'} "
            f"unexpected={' '.join(s + ':' + p for s, p in unexpected) or '-'}",
            flush=True,
        )
        sys.exit(1)
    print("OVGATE OK", flush=True)


if __name__ == "__main__":
    main()
