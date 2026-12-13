# SPDX-License-Identifier: Apache-2.0
"""Add late-bound replicas to a router-ordered permutation layout.

    python late_replicas.py --base dsv41_flash_ep8_agentx_decode \
        --visited fit.npz --heldout test.npz --replicas-per-rank 2 \
        --name dsv41_flash_ep8_agentx_decode_r2 --out layout.json

`--visited` (fit) and `--heldout` (test) hold, per MoE layer `l`, a bool
array `layer_<l>` [steps, experts]: which experts any rank routed rows to in
each decode-sized step of a served run's routing tap.

Per layer, the experts most often selected get one replica each, K per rank,
on the rank with the least selection mass so far (never the expert's own).
The layout keeps the base's primaries first on every rank, so the model stays
router-ordered (vllm_torchtpu.expert_placement.router_ordered_split), and
the push fused EP op binds each step's replicated experts to the copy whose
rank visits fewer experts (plan_kernel._late_bind). `meta` records each
layer's held-out busiest-rank visited-expert count, before and after, under
that same greedy rule.
"""

import argparse
import json
import os

import numpy as np

SHIPPED = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../../src/vllm_torchtpu/expert_placements",
)


def resolve(value):
    """A path as given, or a shipped layout's name -> its file."""
    return value if os.path.exists(value) else os.path.join(SHIPPED, f"{value}.json")


def choose_replicas(freq, owner, shards, per_rank):
    """[(expert, primary rank, replica rank)], hottest first."""
    mass = np.bincount(owner, weights=freq, minlength=shards).astype(float)
    taken = np.zeros(shards, int)
    pairs = []
    for e in np.argsort(-freq, kind="stable"):
        if len(pairs) == shards * per_rank:
            break
        cand = [r for r in range(shards) if r != owner[e] and taken[r] < per_rank]
        if not cand:
            continue
        r = min(cand, key=lambda x: mass[x])
        taken[r] += 1
        mass[r] += freq[e] / 2
        mass[owner[e]] -= freq[e] / 2
        pairs.append((int(e), int(owner[e]), r))
    return pairs


def busiest(visited, owner, shards, pairs=()):
    """Busiest rank's visited experts per step under the kernel's rule."""
    moved = {e: (a, b) for e, a, b in pairs}
    fixed = visited.copy()
    fixed[:, list(moved)] = False
    load = np.stack([fixed[:, owner == r].sum(1) for r in range(shards)], 1)
    for e, (a, b) in moved.items():
        hit = visited[:, e]
        to_b = hit & (load[:, b] < load[:, a])
        load[:, b] += to_b
        load[:, a] += hit & ~to_b
    return load.max(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--visited", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--replicas-per-rank", type=int, default=2)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(resolve(args.base)) as f:
        base = json.load(f)
    shards, experts = base["shards"], base["experts"]
    k = args.replicas_per_rank
    visited, heldout = np.load(args.visited), np.load(args.heldout)
    layers, before, after = {}, {}, {}
    for key, ranks in base["layers"].items():
        owner = np.empty(experts, int)
        for r, held in enumerate(ranks):
            owner[held] = r
        freq = visited[f"layer_{key}"].sum(0).astype(float)
        pairs = choose_replicas(freq, owner, shards, k)
        test = heldout[f"layer_{key}"].astype(bool)
        before[key] = round(float(busiest(test, owner, shards).mean()), 3)
        after[key] = round(float(busiest(test, owner, shards, pairs).mean()), 3)
        extra = [[] for _ in range(shards)]
        for e, _, r in pairs:
            extra[r].append(e)
        layers[key] = [list(held) + extra[r] for r, held in enumerate(ranks)]
        print(f"layer {key}: busiest rank visits {before[key]} -> {after[key]}")
    out = {
        "experts": experts,
        "shards": shards,
        "slots": experts // shards + k,
        "layers": layers,
        "meta": {
            "name": args.name,
            "base": base.get("meta", {}).get("name", args.base),
            "objective": (
                f"late-bound replicas on {args.base}: per layer the {shards * k} "
                f"most often selected experts get one replica each, {k} per rank, "
                "on the rank with the least selection mass; the push fused EP op "
                "binds each step's replicated experts to the copy on the rank "
                "visiting fewer experts"
            ),
            "source": base.get("meta", {}).get("source", ""),
            "busiest_visits_heldout_router_ordered": before,
            "busiest_visits_heldout_late_bound": after,
        },
    }
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
