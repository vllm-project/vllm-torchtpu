#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-layer MoE routing statistics of VLLM_TPU_MOE_ROUTE_DUMP samples.

    Q38_FORM=b1 PYTHONPATH=src python scripts/q38_moe_route_stats.py \
        <moeroute dir | sampleNN.npz ...> [--json OUT]

For every sample and target MoE layer: the experts each expert-parallel rank
touches (rank = expert id // 64), and the rank with the most routed-mode tiles
(8-row blocks holding one of an expert's rows, 8 blocks a tile) with its tiles
and touched experts, over the step's valid rows and over all m rows of the call
(padded rows keep their expert ids). The statistics are routing_dump.layer_stats,
which the engine's MOEROUTE lines also print.
"""

import argparse
import glob
import json
import os

import numpy as np
from vllm_torchtpu.models.vllm.qwen4_exp.routing_dump import layer_stats, summarize


def _files(paths):
    out = []
    for p in paths:
        out += (
            sorted(glob.glob(os.path.join(p, "sample*.npz")))
            if os.path.isdir(p)
            else [p]
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", help="write every layer's statistics here")
    a = ap.parse_args()
    report = []
    for path in _files(a.paths):
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        topk, valid = z["topk_ids"], z["valid"]
        names = meta.get("layers") or [str(i) for i in range(len(topk))]
        print(
            f"== {path}: sample {meta['sample']} t={meta['elapsed']:.1f}s "
            f"since_profile={meta['since_profile']} m={meta['m']} "
            f"tokens={meta['tokens']} requests={meta['requests']} layers={len(topk)}"
        )
        print(
            f"{'layer':40s} {'valid':>5s} {'busy':>4s} {'tiles':>5s} {'touch':>5s} | "
            f"{'m':>4s} {'busy':>4s} {'tiles':>5s} | touched a rank (valid rows)"
        )
        lv, la = [], []
        for name, ids, v in zip(names, topk, valid):
            sv, sa = layer_stats(ids, int(v)), layer_stats(ids, meta["m"])
            lv.append(sv)
            la.append(sa)
            touched = " ".join(f"{t:2d}" for t in sv["touched"])
            print(
                f"{name[-40:]:40s} {sv['rows']:5d} {sv['busiest']:4d} "
                f"{sv['busiest_tiles']:5d} {sv['busiest_touched']:5d} | "
                f"{sa['rows']:4d} {sa['busiest']:4d} {sa['busiest_tiles']:5d} | "
                f"{touched}"
            )
        print("valid rows:", json.dumps(summarize(lv), sort_keys=True))
        print("all m rows:", json.dumps(summarize(la), sort_keys=True))
        report.append({"file": path, "meta": meta, "valid_rows": lv, "all_rows": la})
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
