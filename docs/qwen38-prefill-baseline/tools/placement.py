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
"""Where each TPU worker's chips sit in the slice, and node orders whose pipeline stages
are chip boxes (stdlib only).

libtpu's slice builder assigns chip coordinates from the ICI links it discovers, not
from task ids, and every server process logs its chip's place: "tpu::System initialized,
current host id: N, logical device ids: a,b" (N = chip index over the slice's chip grid,
x fastest, then y, then z). On Exos the TPU worker ids (JobSet indices) need not follow
that grid: in one 2x2x4 job worker 0 held z-plane 3 and worker 2 z-plane 0. vLLM's
global rank is node rank x 8 + local rank, so a pipeline stage of h hosts is node ranks
[h*s, h*(s+1)); NODE_ORDER (worker of each node rank) picks the hosts of every stage.

MAP file: one line per worker, "WORKER ID,ID,..." (the chip indices that worker's
processes logged). DIMS: the chip grid, x,y,z (2,2,4 for the 2x2x4 slice, 2,4,4 for the
2x4x4). HOST_BOUNDS: one host's chips, x,y,z (2,2,1 for a tpu7x host on both slices).

  placement.py report --map F --dims X,Y,Z --pp PP --order "W0 W1 ..."   PLACEMENT
        lines: each worker's chip box, each stage's box for that node order (box = the
        stage's chips fill their bounding box), and the suggestion
  placement.py suggest --map F --dims X,Y,Z --pp PP                      the suggested
  node order, comma-separated placement.py shapes --map F --dims X,Y,Z --pp PP --order
        "W0 W1 ..."   each stage's box for that node order, "+"-joined
        (2x2x2+2x2x2+...), or "unknown" (exit 1) for a map the checks below refuse
  placement.py check --map F --dims X,Y,Z --pp PP --nhost N --order "W0 W1 ..."   one
        CHECK line on that node order (the harness's boot-time test): verdict=ok (exit
        0) when every stage of several hosts is a box (stages of one host always are),
           verdict=nonbox (exit 3) with non_box= (those stages), verdict=unknown (exit
           4) for a
        map the checks below refuse; with stages of several hosts on a map that decodes,
        also suggest= (the suggested order), suggest_stages= and suggest_non_box= (its
        stage boxes and how many are not boxes) and suggest_better= (1 when its stages
        score better than the given order's, e.g. 2x2x2 cubes against 2x4x1 planes; 0
        for the same stages in another order); reason= (free text) ends the line

The suggestion groups the workers into PP stages whose chips form boxes (fewest non-box
stages, then the smallest longest side: a 2x2x2 cube before a 2x4x1 plane), keeps worker
0 first, orders the stages so consecutive ones are close, and within a stage puts the
host nearest the previous stage first. A map that does not cover every worker with
distinct chips gives no stage boxes (report) and no suggestion (suggest prints the
worker order and exits 1). Neither does a map whose chip indices do not decode, x
fastest, into one HOST_BOUNDS box per worker ("decode mismatch"): the 2x2x4 logs cannot
tell x-fastest from y-fastest numbering (x and y both span 2), so the 2x4x4 decode is
checked on every map rather than assumed; a y-fastest numbering there decodes each host
as a 2x3x1 non-box.
"""

import argparse
import itertools
import sys


def load_map(path):
    chips = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            chips[int(parts[0])] = sorted({int(t) for t in parts[1].split(",") if t})
    return chips


def coords(c, dims):
    x, y, _ = dims
    return (c % x, (c // x) % y, c // (x * y))


def box_of(chip_ids, dims):
    pts = [coords(c, dims) for c in chip_ids]
    lo = tuple(min(p[i] for p in pts) for i in range(3))
    hi = tuple(max(p[i] for p in pts) for i in range(3))
    ext = tuple(hi[i] - lo[i] + 1 for i in range(3))
    return lo, hi, ext


def is_box(chip_ids, dims):
    _, _, ext = box_of(chip_ids, dims)
    return ext[0] * ext[1] * ext[2] == len(set(chip_ids))


def center(chip_ids, dims):
    pts = [coords(c, dims) for c in chip_ids]
    return tuple(sum(p[i] for p in pts) / len(pts) for i in range(3))


def dist(a, b):
    return sum(abs(a[i] - b[i]) for i in range(3))


def valid(chips, nhost, dims):
    """The map covers workers 0..nhost-1, each with chips inside the grid, no chip
    twice."""
    if sorted(chips) != list(range(nhost)) or any(not v for v in chips.values()):
        return False
    seen = [c for v in chips.values() for c in v]
    return len(seen) == len(set(seen)) and all(
        0 <= c < dims[0] * dims[1] * dims[2] for c in seen
    )


def decode_mismatch(chips, dims, host_bounds):
    """None if every worker's chips decode (x fastest) to exactly one host box of
    HOST_BOUNDS extents, else what does not."""
    want = host_bounds[0] * host_bounds[1] * host_bounds[2]
    bad = []
    for w in sorted(chips):
        ids = chips[w]
        _, _, ext = box_of(ids, dims)
        if len(ids) != want or ext != tuple(host_bounds) or not is_box(ids, dims):
            bad.append(f"w{w}={fmt_box(ids, dims)}")
    if not bad:
        return None
    return (
        f"{len(bad)} of {len(chips)} workers do not decode to one "
        f"{'x'.join(map(str, host_bounds))} host box "
        f"({' '.join(bad)})"
    )


def groupings(workers, h):
    """Partitions of WORKERS (worker 0 first) into groups of h, the group holding
    workers[0] first."""
    if not workers:
        yield []
        return
    first, rest = workers[0], workers[1:]
    for mates in itertools.combinations(rest, h - 1):
        left = [w for w in rest if w not in mates]
        for tail in groupings(left, h):
            yield [(first,) + mates] + tail


def group_score(groups, chips, dims):
    """(stages that are not boxes, sum of the stages' longest sides, sum of all their
    sides): lower is better, the same for any order of the groups or of the workers
    inside one."""
    union = lambda g: [c for w in g for c in chips[w]]  # noqa: E731
    exts = [box_of(union(g), dims)[2] for g in groups]
    return (
        sum(not is_box(union(g), dims) for g in groups),
        sum(max(e) for e in exts),
        sum(sum(e) for e in exts),
    )


def suggest(chips, dims, pp):
    nhost = len(chips)
    h = nhost // pp
    workers = list(range(nhost))
    union = lambda g: [c for w in g for c in chips[w]]  # noqa: E731

    def score(groups):
        return group_score(groups, chips, dims)

    best = min(groupings(workers, h), key=score)
    # Stage order: the group of worker 0 first, then the order with the shortest path
    # between stage centers.
    head, others = best[0], best[1:]
    cen = {g: center(union(g), dims) for g in best}

    def path_len(seq):
        return sum(dist(cen[a], cen[b]) for a, b in zip(seq, seq[1:], strict=False))

    stages = [head] + list(
        min(itertools.permutations(others), key=lambda p: path_len([head] + list(p)))
        if others
        else []
    )
    order = []
    for s, g in enumerate(stages):
        if h == 1:
            order.append(g[0])
            continue
        if s == 0:
            rest = [w for w in g if w != 0]
            seq = [0] + list(
                min(
                    itertools.permutations(rest),
                    key=lambda p: ring_len([0] + list(p), chips, dims),
                )
            )
        else:
            prev = center(chips[order[-1]], dims)
            start = min(g, key=lambda w: (dist(center(chips[w], dims), prev), w))
            rest = [w for w in g if w != start]
            seq = [start] + list(
                min(
                    itertools.permutations(rest),
                    key=lambda p: ring_len([start] + list(p), chips, dims),
                )
            )
        order.extend(seq)
    return order, score(best)


def ring_len(seq, chips, dims):
    """Center distance around the hosts of one stage in rank order (its PCP ring crosses
    them in that order)."""
    if len(seq) < 2:
        return 0
    cs = [center(chips[w], dims) for w in seq]
    return sum(dist(cs[i], cs[(i + 1) % len(cs)]) for i in range(len(cs)))


def fmt_box(chip_ids, dims):
    lo, hi, ext = box_of(chip_ids, dims)
    ranges = ",".join(
        f"{a}" if a == b else f"{a}-{b}" for a, b in zip(lo, hi, strict=True)
    )
    kind = "x".join(map(str, ext)) + ("" if is_box(chip_ids, dims) else "-NOT-A-BOX")
    return f"[{ranges}]{kind}"


def check(chips, dims, pp, nhost, order, host_bounds):
    """(verdict, fields) for ORDER's pipeline stages: "ok" when every stage of several
    hosts fills its chip box (a stage of one host always counts as a box, whatever the
    map says), "nonbox" with the stages that do not and the suggested order, "unknown"
    when the map or the order cannot say."""
    fields = {
        "pp": pp,
        "hosts_per_stage": nhost // pp if pp and nhost % pp == 0 else "na",
        "order": ",".join(map(str, order)),
    }
    if not pp or nhost % pp or sorted(order) != list(range(nhost)):
        return "unknown", {
            **fields,
            "reason": f"node order {fields['order']} is not a permutation of {nhost} "
            f"workers "
            f"in {pp} stages",
        }
    h = nhost // pp
    if h == 1:
        return "ok", {**fields, "reason": "single-host stages"}
    if len(dims) != 3 or len(host_bounds) != 3 or not valid(chips, nhost, dims):
        return "unknown", {
            **fields,
            "reason": f"unusable map (needs workers "
            f"0..{nhost - 1} with distinct "
            f"chips)",
        }
    mismatch = decode_mismatch(chips, dims, host_bounds)
    if mismatch:
        return "unknown", {**fields, "reason": f"decode mismatch: {mismatch}"}

    def kinds(seq):
        return [
            fmt_box(
                [c for w in seq[h * s : h * (s + 1)] for c in chips[w]], dims
            ).split("]")[1]
            for s in range(pp)
        ]

    stages = kinds(order)
    fields["stages"] = "+".join(stages)
    bad = [f"s{s}" for s, kind in enumerate(stages) if kind.endswith("-NOT-A-BOX")]
    best, score = suggest(chips, dims, pp)
    better = score < group_score(
        [order[h * s : h * (s + 1)] for s in range(pp)], chips, dims
    )
    sug = {
        "suggest": ",".join(map(str, best)),
        "suggest_stages": "+".join(kinds(best)),
        "suggest_non_box": score[0],
        "suggest_better": int(better),
    }
    if not bad:
        return "ok", {**fields, **sug, "reason": "every stage is a box"}
    return "nonbox", {
        **fields,
        "non_box": ",".join(bad),
        **sug,
        "reason": f"{len(bad)} of {pp} stages are not chip boxes",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("report", "suggest", "shapes", "check"))
    ap.add_argument("--map", required=True)
    ap.add_argument("--dims", required=True)
    ap.add_argument("--pp", type=int, required=True)
    ap.add_argument("--order", default="")
    ap.add_argument("--nhost", type=int, default=0)
    ap.add_argument("--host-bounds", default="2,2,1")
    a = ap.parse_args()
    dims = tuple(int(t) for t in a.dims.split(","))
    host_bounds = tuple(int(t) for t in a.host_bounds.split(","))
    chips = load_map(a.map)
    nhost = a.nhost or len(chips)
    ok = len(dims) == 3 and nhost % a.pp == 0 and valid(chips, nhost, dims)
    mismatch = (
        decode_mismatch(chips, dims, host_bounds)
        if ok and len(host_bounds) == 3
        else None
    )
    ok = ok and len(host_bounds) == 3 and mismatch is None
    order = [int(t) for t in a.order.split()] if a.order else list(range(nhost))
    h = nhost // a.pp if a.pp else 0
    if a.cmd == "check":
        verdict, fields = check(chips, dims, a.pp, nhost, order, host_bounds)
        reason = fields.pop("reason")
        print(
            " ".join(
                [f"CHECK verdict={verdict}"]
                + [f"{k}={v}" for k, v in fields.items()]
                + [f"reason={reason}"]
            )
        )
        sys.exit({"ok": 0, "nonbox": 3}.get(verdict, 4))
    if a.cmd == "suggest":
        if not ok:
            print(",".join(map(str, range(nhost))))
            sys.exit(1)
        order, _ = suggest(chips, dims, a.pp)
        print(",".join(map(str, order)))
        return
    if a.cmd == "shapes":
        if not ok or sorted(order) != list(range(nhost)):
            print("unknown")
            sys.exit(1)
        print(
            "+".join(
                fmt_box(
                    [c for w in order[h * s : h * (s + 1)] for c in chips[w]], dims
                ).split("]")[1]
                for s in range(a.pp)
            )
        )
        return
    if mismatch:
        print(f"PLACEMENT decode mismatch: {mismatch}; no stage boxes, no suggestion")
        return
    if not ok:
        print(
            f"PLACEMENT unusable map (needs workers 0..{nhost - 1} with "
            f"distinct chips; got {chips}): no stage boxes"
        )
        return
    print(
        "PLACEMENT workers "
        + " ".join(f"w{w}={fmt_box(chips[w], dims)}" for w in range(nhost))
    )
    stages = [order[h * s : h * (s + 1)] for s in range(a.pp)]
    print(
        f"PLACEMENT stages pp={a.pp} hosts_per_stage={h} "
        f"node_order={','.join(map(str, order))} "
        + " ".join(
            f"s{s}={'+'.join(f'w{w}' for w in g)}:"
            f"{fmt_box([c for w in g for c in chips[w]], dims)}"
            for s, g in enumerate(stages)
        )
    )
    best, score = suggest(chips, dims, a.pp)
    print(
        f"PLACEMENT suggest pp={a.pp} NODE_ORDER={','.join(map(str, best))} "
        f"non_box_stages={score[0]} "
        f"max_sides={score[1]}"
    )


if __name__ == "__main__":
    main()
