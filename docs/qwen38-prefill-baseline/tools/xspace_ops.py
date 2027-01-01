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
"""Per-plane op totals of every XProf trace under a directory.

For each .xplane.pb(.gz) file: the planes present, and for every /device:* plane
the summed duration (ms) and count per op name on its op lines ("XLA Ops" and
any line whose name contains "Ops"), top N. Shows on which plane (TensorCore or
SparseCore) an op ran.

usage: xspace_ops.py DIR [TOP_N] [FILTER_REGEX]
"""

import glob
import gzip
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xspace_parse import (  # noqa: E402
    _iter_fields,
    _parse_event_meta_full,
    _parse_xevent,
)


def planes(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        buf = memoryview(f.read())
    for fn, w, v in _iter_fields(buf, 0, len(buf)):
        if fn != 1 or w != 2:
            continue
        name, lines, emeta = "", [], {}
        for pfn, pw, pv in _iter_fields(buf, v[0], v[1]):
            if pfn == 2 and pw == 2:
                name = bytes(buf[pv[0] : pv[1]]).decode("utf-8", "replace")
            elif pfn == 3 and pw == 2:
                lines.append(pv)
            elif pfn == 4 and pw == 2:
                k, nm, dn, _ = _parse_event_meta_full(buf, pv[0], pv[1])
                emeta[k] = nm or dn
        out = {}
        for ls, le in lines:
            lname, evs = "", []
            for lfn, lw, lv in _iter_fields(buf, ls, le):
                if lfn in (2, 11) and lw == 2 and not lname:
                    lname = bytes(buf[lv[0] : lv[1]]).decode("utf-8", "replace")
                elif lfn == 4 and lw == 2:
                    evs.append(_parse_xevent(buf, lv[0], lv[1]))
            out.setdefault(lname, []).extend(evs)
        yield name, out, emeta


def main():
    root = sys.argv[1]
    top = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    filt = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
    for path in sorted(
        glob.glob(os.path.join(root, "**", "*.xplane.pb*"), recursive=True)
    ):
        print(f"== {path}")
        for pname, lines, emeta in planes(path):
            if not pname.startswith("/device:"):
                continue
            print(f"  plane {pname}: lines {sorted(lines)}")
            for lname, evs in lines.items():
                if "Ops" not in lname:
                    continue
                agg = defaultdict(lambda: [0.0, 0])
                for _off, dur, mid in evs:
                    nm = emeta.get(mid, str(mid)).split(" = ")[0].lstrip("%")
                    nm = re.sub(r"\.\d+$", "", nm)
                    agg[nm][0] += dur / 1e9  # ps -> ms
                    agg[nm][1] += 1
                rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
                if filt:
                    rows = [r for r in rows if filt.search(r[0])]
                for nm, (ms, n) in rows[:top]:
                    print(f"    [{lname}] {nm[:70]:70s} {ms:9.3f} ms x{n}")


if __name__ == "__main__":
    main()
