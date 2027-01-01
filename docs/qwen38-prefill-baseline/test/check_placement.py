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
"""Local check of tools/placement.py (stdlib only, no TPU).

Maps: a 2x2x4 job of 2026-12-17 (main d6242fdd8 tree, 4 hosts: workers 0-3 logged chips
12-15, 4-7, 0-3, 8-11, i.e. z-planes 3, 1, 0, 2), and synthetic 2x4x4 maps (8 hosts of
2x2x1 chips): worker ids y-block fastest, z fastest, a scrambled assignment, chips
numbered y fastest (refused: decode mismatch) and 1x4x1 rows; the 2x4x4 placement of an
FP8 job of 2026-12-31 (worker order: 3 of 4 pp4 stages not boxes) for `check`, the
harness's boot-time verdict.

usage: python3 -I check_placement.py
"""

import os
import random
import subprocess
import sys
import tempfile

TOOL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tools", "placement.py"
)
TMP = tempfile.mkdtemp(prefix="placement-")
fails = 0


def expect(cond, what):
    global fails
    fails += not cond
    print(("OK   " if cond else "FAIL ") + what)


def write_map(name, chips):
    path = os.path.join(TMP, name)
    with open(path, "w") as f:
        for w, ids in chips.items():
            f.write(f"{w} {','.join(map(str, ids))}\n")
    return path


def run(*args):
    r = subprocess.run(
        [sys.executable, "-I", TOOL, *args], capture_output=True, text=True
    )
    return r.returncode, r.stdout


def map8(pos_of):
    """Worker -> chips for a 2x4x4 grid (x 2, y 4, z 4), each worker a 2x2x1 block at
    (y-block, z) = pos_of(w)."""
    out = {}
    for w in range(8):
        yb, z = pos_of(w)
        base = 4 * yb + 8 * z
        out[w] = [base, base + 1, base + 2, base + 3]
    return out


def stage_kinds(report):
    line = [x for x in report.splitlines() if x.startswith("PLACEMENT stages")][0]
    return [
        tok.split("]")[1] for tok in line.split() if tok.startswith("s") and "]" in tok
    ]


def suggested(report):
    line = [x for x in report.splitlines() if x.startswith("PLACEMENT suggest")][0]
    return line.split("NODE_ORDER=")[1].split()[0]


# Dec 17 2x2x4 job: hosts along z only.
j4 = write_map(
    "j4.map", {0: [12, 13, 14, 15], 1: [4, 5, 6, 7], 2: [0, 1, 2, 3], 3: [10, 11, 8, 9]}
)
rc, out = run(
    "report", "--map", j4, "--dims", "2,2,4", "--pp", "2", "--order", "0 1 2 3"
)
print(out)
expect(
    rc == 0 and stage_kinds(out) == ["2x2x3-NOT-A-BOX", "2x2x3-NOT-A-BOX"],
    "Dec 17 4-host job, pp2 in worker order: neither stage is a box (workers "
    "0,1 sit at z 3 and 1)",
)
expect(suggested(out) == "0,3,1,2", "pp2 suggestion pairs z-adjacent hosts: 0,3,1,2")
rc, out = run(
    "report", "--map", j4, "--dims", "2,2,4", "--pp", "2", "--order", "0 3 1 2"
)
expect(stage_kinds(out) == ["2x2x2", "2x2x2"], "pp2 with 0,3,1,2: both stages 2x2x2")
rc, out = run("suggest", "--map", j4, "--dims", "2,2,4", "--pp", "4")
expect(
    rc == 0 and out.strip() == "0,3,1,2", "pp4 suggestion walks z: 0,3,1,2 (z 3,2,1,0)"
)

# 2x4x4, worker ids y-block fastest: worker order gives 2x4x1 planes, the static
# 0,2,1,3,4,6,5,7 gives cubes.
yfast = write_map("yfast.map", map8(lambda w: (w % 2, w // 2)))
rc, out = run("report", "--map", yfast, "--dims", "2,4,4", "--pp", "4")
expect(
    stage_kinds(out) == ["2x4x1"] * 4, "y-fastest ids, pp4 worker order: 2x4x1 planes"
)
rc, out = run(
    "report",
    "--map",
    yfast,
    "--dims",
    "2,4,4",
    "--pp",
    "4",
    "--order",
    "0 2 1 3 4 6 5 7",
)
expect(
    stage_kinds(out) == ["2x2x2"] * 4, "y-fastest ids, pp4 0,2,1,3,4,6,5,7: 2x2x2 cubes"
)
order = suggested(out)
rc, out = run(
    "report",
    "--map",
    yfast,
    "--dims",
    "2,4,4",
    "--pp",
    "4",
    "--order",
    order.replace(",", " "),
)
expect(
    stage_kinds(out) == ["2x2x2"] * 4 and order.startswith("0,"),
    f"y-fastest suggestion {order}: cubes",
)

# 2x4x4, worker ids z fastest: the same static order breaks the stages; the suggestion
# still finds cubes.
zfast = write_map("zfast.map", map8(lambda w: (w // 4, w % 4)))
rc, out = run(
    "report",
    "--map",
    zfast,
    "--dims",
    "2,4,4",
    "--pp",
    "4",
    "--order",
    "0 2 1 3 4 6 5 7",
)
expect(
    stage_kinds(out).count("2x2x2") < 4,
    "z-fastest ids, pp4 0,2,1,3,4,6,5,7: not all stages are cubes",
)
order = suggested(out)
rc, out = run(
    "report",
    "--map",
    zfast,
    "--dims",
    "2,4,4",
    "--pp",
    "4",
    "--order",
    order.replace(",", " "),
)
expect(stage_kinds(out) == ["2x2x2"] * 4, f"z-fastest suggestion {order}: cubes")

# Scrambled assignments: the suggestion always gives cube stages (pp4) and 16-chip boxes
# (pp2), worker 0 first.
rng = random.Random(7)
for trial in range(5):
    perm = list(range(8))
    rng.shuffle(perm)
    scr = write_map(f"scr{trial}.map", map8(lambda w, p=perm: (p[w] % 2, p[w] // 2)))
    rc4, o4 = run("suggest", "--map", scr, "--dims", "2,4,4", "--pp", "4")
    _, r4 = run(
        "report",
        "--map",
        scr,
        "--dims",
        "2,4,4",
        "--pp",
        "4",
        "--order",
        o4.strip().replace(",", " "),
    )
    rc2, o2 = run("suggest", "--map", scr, "--dims", "2,4,4", "--pp", "2")
    _, r2 = run(
        "report",
        "--map",
        scr,
        "--dims",
        "2,4,4",
        "--pp",
        "2",
        "--order",
        o2.strip().replace(",", " "),
    )
    expect(
        rc4 == 0
        and rc2 == 0
        and stage_kinds(r4) == ["2x2x2"] * 4
        and all(k in ("2x4x2", "2x2x4") for k in stage_kinds(r2))
        and o4.startswith("0,")
        and o2.startswith("0,"),
        f"scrambled ids {perm}: pp4 {o4.strip()} cubes, pp2 {o2.strip()} boxes "
        f"{stage_kinds(r2)}",
    )

# 2x4x4 chips numbered y fastest (id = y + 4x + 8z), worker w at y-block w % 2, z w //
# 2: decoded x fastest, every worker is a 2x3x1 non-box. The decode check refuses the
# map instead of suggesting 0,1,3,2,4,5,7,6 (which pairs the two y-blocks of a z-plane:
# 2x4x1 planes on the real grid).
ymap = {
    w: sorted(
        y + 4 * x + 8 * (w // 2) for x in (0, 1) for y in (2 * (w % 2), 2 * (w % 2) + 1)
    )
    for w in range(8)
}
yfirst = write_map("yfirst.map", ymap)
rc, out = run("suggest", "--map", yfirst, "--dims", "2,4,4", "--pp", "4")
expect(
    rc == 1 and out.strip() == "0,1,2,3,4,5,6,7",
    "y-fastest numbering: no suggestion (worker order, exit 1)",
)
rc, out = run("report", "--map", yfirst, "--dims", "2,4,4", "--pp", "4")
expect(
    rc == 0 and "decode mismatch" in out and "2x3x1-NOT-A-BOX" in out,
    "y-fastest numbering: report says decode mismatch (2x3x1 non-boxes)",
)
rc, out = run(
    "shapes",
    "--map",
    yfirst,
    "--dims",
    "2,4,4",
    "--pp",
    "4",
    "--order",
    "0 1 2 3 4 5 6 7",
)
expect(
    rc == 1 and out.strip() == "unknown", "y-fastest numbering: stage shapes unknown"
)
# A worker whose 4 chips form a 1x4x1 row is not a host box either.
row = write_map(
    "row.map",
    {
        0: [0, 2, 4, 6],
        1: [1, 3, 5, 7],
        **{w: [8 * (w // 2) + 4 * (w % 2) + i for i in range(4)] for w in range(2, 8)},
    },
)
rc, out = run("suggest", "--map", row, "--dims", "2,4,4", "--pp", "4")
expect(rc == 1, "1x4x1 rows: no suggestion")
# Stage shapes for an order (the RESULT line's stages= field).
rc, out = run(
    "shapes",
    "--map",
    yfast,
    "--dims",
    "2,4,4",
    "--pp",
    "4",
    "--order",
    "0 2 1 3 4 6 5 7",
)
expect(
    rc == 0 and out.strip() == "2x2x2+2x2x2+2x2x2+2x2x2",
    f"y-block-fastest ids, 0,2,1,3,4,6,5,7: {out.strip()}",
)
rc, out = run(
    "shapes",
    "--map",
    yfast,
    "--dims",
    "2,4,4",
    "--pp",
    "4",
    "--order",
    "0 1 2 3 4 5 6 7",
)
expect(
    rc == 0 and out.strip() == "2x4x1+2x4x1+2x4x1+2x4x1",
    f"y-block-fastest ids, worker order: {out.strip()}",
)
rc, out = run(
    "shapes", "--map", j4, "--dims", "2,2,4", "--pp", "2", "--order", "0 1 2 3"
)
expect(
    rc == 0 and out.strip() == "2x2x3-NOT-A-BOX+2x2x3-NOT-A-BOX",
    f"Dec 17 map, pp2 worker order: {out.strip()}",
)


# check: the harness's boot-time verdict on an arm's node order (one CHECK line; exit 0
# ok, 3 nonbox, 4 unknown).
def check(m, dims, pp, order, nhost):
    rc, out = run(
        "check",
        "--map",
        m,
        "--dims",
        dims,
        "--pp",
        str(pp),
        "--nhost",
        str(nhost),
        "--order",
        order,
    )
    line = out.strip()
    fields = dict(t.split("=", 1) for t in line.split(" reason=")[0].split()[1:])
    return rc, fields, line


# The FP8 job's arm 0 (2x4x4, pp4pcp16 in worker order): the placement its
# ARM_BOOT_FAILED PLACEMENT line showed.
incident = write_map(
    "incident.map",
    {
        0: [24, 25, 26, 27],
        1: [20, 21, 22, 23],
        2: [4, 5, 6, 7],
        3: [28, 29, 30, 31],
        4: [0, 1, 2, 3],
        5: [16, 17, 18, 19],
        6: [8, 9, 10, 11],
        7: [12, 13, 14, 15],
    },
)
rc, f, line = check(incident, "2,4,4", 4, "0 1 2 3 4 5 6 7", 8)
print(line)
expect(
    rc == 3
    and f["verdict"] == "nonbox"
    and f["non_box"] == "s0,s1,s2"
    and f["stages"] == "2x4x2-NOT-A-BOX+2x2x4-NOT-A-BOX+2x2x3-NOT-A-BOX+2x4x1"
    and f["suggest"] == "0,5,1,3,7,2,4,6"
    and f["suggest_non_box"] == "0"
    and f["suggest_stages"] == "2x2x2+2x2x2+2x2x2+2x2x2"
    and f["suggest_better"] == "1",
    "incident map, pp4 worker order: nonbox s0,s1,s2 (exit 3); suggests "
    "0,5,1,3,7,2,4,6 = four cubes (better)",
)
rc, f, line = check(incident, "2,4,4", 4, "0 5 1 3 7 2 4 6", 8)
expect(
    rc == 0
    and f["verdict"] == "ok"
    and f["stages"] == "2x2x2+2x2x2+2x2x2+2x2x2"
    and f["suggest"] == "0,5,1,3,7,2,4,6"
    and f["suggest_better"] == "0",
    "incident map, suggested order: ok, nothing better (suggest_better=0)",
)
rc, f, line = check(incident, "2,4,4", 4, "0 5 1 3 6 4 7 2", 8)
expect(
    rc == 0 and f["stages"] == "2x2x2+2x2x2+2x2x2+2x2x2" and f["suggest_better"] == "0",
    "incident map, the same cubes in another stage and host order: ok, "
    "suggest_better=0 (no restart for order alone)",
)
rc, f, line = check(incident, "2,4,4", 4, "0 2 1 3 4 6 5 7", 8)
expect(
    rc == 3 and f["non_box"] == "s0,s3",
    "incident map, the static cube order 0,2,1,3,4,6,5,7: nonbox s0,s3",
)
rc, f, line = check(incident, "2,4,4", 2, "0 1 2 3 4 5 6 7", 8)
expect(
    rc == 3
    and f["suggest_non_box"] == "0"
    and all(k in ("2x4x2", "2x2x4") for k in f["suggest_stages"].split("+")),
    f"incident map, pp2 worker order: nonbox; suggestion {f.get('suggest')} "
    f"gives {f.get('suggest_stages')}",
)
rc, f, line = check(incident, "2,4,4", 8, "0 1 2 3 4 5 6 7", 8)
expect(
    rc == 0 and f["verdict"] == "ok" and "stages" not in f,
    "pp8 (one host per stage): ok without looking at boxes",
)
rc, f, line = check(
    write_map("dup4.map", {w: [0, 1, 2, 3] for w in range(4)}), "2,2,4", 4, "0 1 2 3", 4
)
expect(
    rc == 0 and f["verdict"] == "ok",
    "16-chip pp4 (one host per stage): ok even on an unusable map",
)
rc, f, line = check(incident, "2,4,4", 1, "0 1 2 3 4 5 6 7", 8)
expect(
    rc == 0 and f["stages"] == "2x4x4", "PP1 over all hosts: the whole slice is one box"
)
rc, f, line = check(yfast, "2,4,4", 4, "0 1 2 3 4 5 6 7", 8)
expect(
    rc == 0
    and f["stages"] == "2x4x1+2x4x1+2x4x1+2x4x1"
    and f["suggest_better"] == "1"
    and f["suggest_stages"] == "2x2x2+2x2x2+2x2x2+2x2x2"
    and f["suggest"] == "0,2,3,1,5,7,6,4",
    "y-block-fastest ids, worker order: planes are boxes (ok); the cube order "
    "0,2,3,1,5,7,6,4 scores better",
)
rc, f, line = check(yfast, "2,4,4", 2, "0 1 2 3 4 5 6 7", 8)
expect(
    rc == 0 and f["stages"] == "2x4x2+2x4x2" and f["suggest_better"] == "0",
    "y-block-fastest ids, pp2 worker order: 2x4x2 boxes, nothing better "
    "(suggest_better=0)",
)
rc, f, line = check(yfast, "2,4,4", 1, "0 1 2 3 4 5 6 7", 8)
expect(
    rc == 0 and f["stages"] == "2x4x4" and f["suggest_better"] == "0",
    "PP1: the whole slice, suggest_better=0",
)
order = f["suggest"].split(",")
expect(
    order[0] == "0" and sorted(order, key=int) == [str(i) for i in range(8)],
    f"PP1 suggestion {f['suggest']}: every worker once, worker 0 first",
)
rc, f, line = check(j4, "2,2,4", 2, "0 1 2 3", 4)
expect(
    rc == 3 and f["non_box"] == "s0,s1" and f["suggest"] == "0,3,1,2",
    "Dec 17 4-host map, pp2 worker order: nonbox, suggests 0,3,1,2",
)
rc, f, line = check(yfirst, "2,4,4", 4, "0 1 2 3 4 5 6 7", 8)
expect(
    rc == 4 and f["verdict"] == "unknown" and "decode mismatch" in line,
    "y-fastest numbering: unknown (exit 4)",
)
rc, f, line = check(
    write_map("dup8.map", {w: [0, 1, 2, 3] for w in range(8)}),
    "2,4,4",
    4,
    "0 1 2 3 4 5 6 7",
    8,
)
expect(rc == 4 and "unusable map" in line, "duplicate chips: unknown (exit 4)")
rc, f, line = check(incident, "2,4,4", 4, "0 1 2 3 4 5 6", 8)
expect(rc == 4 and "not a permutation" in line, "short node order: unknown (exit 4)")

# Maps that are not usable: duplicate chips (every worker the same host) and a missing
# worker.
dup = write_map("dup.map", {w: [0, 1, 2, 3] for w in range(4)})
rc, out = run("suggest", "--map", dup, "--dims", "2,2,4", "--pp", "2")
expect(
    rc == 1 and out.strip() == "0,1,2,3",
    "duplicate chips: no suggestion (worker order, exit 1)",
)
rc, out = run("report", "--map", dup, "--dims", "2,2,4", "--pp", "2")
expect(rc == 0 and "unusable map" in out, "duplicate chips: report says unusable")
short = write_map("short.map", {0: [12, 13, 14, 15], 1: [4, 5, 6, 7]})
rc, out = run("suggest", "--map", short, "--dims", "2,2,4", "--pp", "2", "--nhost", "4")
expect(rc == 1, "missing workers: no suggestion")
print("ALL_OK" if not fails else f"FAILURES={fails}")
