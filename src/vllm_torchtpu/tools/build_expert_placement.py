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
"""Build a TPU_EXPERT_PLACEMENT table from routing counts.

With linear placement, EP rank r holds the r-th contiguous block of experts.
Real routing sends many more routes to some experts than to others, and the
rank holding the busiest experts sets the pace of every MoE layer. This tool
moves experts between ranks so that each rank's routes come close to the
mean.

Its input is the files ``TPU_MOE_ROUTING_COUNTS_DIR=DIR`` makes each DP engine
and pipeline stage write (``layers/adapter/moe_routing_counts.py``):
``DIR/routing-counts-*.npz`` with ``counts`` [layers, experts] (routes to each
checkpoint expert) and ``layers`` [layers] (each row's table layer index).
Use one DIR per model version and per serving role (prefill, decode): each
role routes its own traffic and may serve its own EP size. The tool sums the
files by layer and balances each layer for the EP size that will serve the
table: experts go largest count first, each to the rank with the smallest
count so far that has a free slot, experts / ranks to a rank (the greedy
packing of vLLM EPLB's ``balanced_packing``). It writes the JSON table
``TPU_EXPERT_PLACEMENT`` reads (``layers/adapter/expert_placement.py``)::

    python -m vllm_torchtpu.tools.build_expert_placement DIR placement.json \\
        --ep-size 32
"""

import argparse
import glob
import json
import os

import numpy as np

# Routing counts files: <TPU_MOE_ROUTING_COUNTS_DIR>/routing-counts-*.npz.
COUNTS_PREFIX = "routing-counts-"


def save_counts(file, layers: np.ndarray, counts: np.ndarray) -> None:
    """Write a routing counts file: each row's table layer index ``layers``
    [layers] and its routes to each checkpoint expert ``counts`` [layers,
    experts], nothing else."""
    np.savez(file, counts=counts, layers=layers)


def load_counts_file(file) -> tuple[np.ndarray, np.ndarray]:
    """A routing counts file's ``layers`` [layers] and ``counts`` [layers,
    experts] (see `save_counts`)."""
    with np.load(file) as data:
        return data["layers"], data["counts"]


def balance(counts: np.ndarray, ep_size: int) -> list[list[int]]:
    """Per EP rank, the experts it holds in slot order, for one layer's
    ``counts`` [experts]: experts / ``ep_size`` to a rank, in ascending order
    within it. Ties go to the lower expert id and the lower rank."""
    counts = np.asarray(counts, dtype=np.float64)
    num_experts = counts.shape[0]
    if num_experts % ep_size:
        raise ValueError(f"{num_experts} experts do not split over {ep_size} ranks")
    load = np.zeros(ep_size)
    free = np.full(ep_size, num_experts // ep_size)
    rank = np.empty(num_experts, dtype=np.int64)
    for e in np.argsort(-counts, kind="stable"):
        open_ranks = np.flatnonzero(free)
        r = open_ranks[np.argmin(load[open_ranks])]
        rank[e] = r
        load[r] += counts[e]
        free[r] -= 1
    return [np.flatnonzero(rank == r).tolist() for r in range(ep_size)]


def load_counts(paths) -> dict[int, np.ndarray]:
    """Routes per expert [experts] (int64) of each table layer, in layer
    order, summed over routing counts files and directories of them."""
    files = []
    for path in paths:
        if not os.path.isdir(path):
            files.append(path)
            continue
        found = sorted(
            glob.glob(os.path.join(glob.escape(path), COUNTS_PREFIX + "*.npz"))
        )
        if not found:
            raise ValueError(f"{path}: no {COUNTS_PREFIX}*.npz files")
        files += found
    totals: dict[int, np.ndarray] = {}
    for file in files:
        try:
            layers, rows = load_counts_file(file)
        except Exception as e:
            raise ValueError(f"{file}: not a routing counts file ({e})") from e
        for layer, row in zip(layers.tolist(), rows, strict=True):
            row = np.asarray(row, dtype=np.int64)
            total = totals.setdefault(layer, np.zeros_like(row))
            if total.shape != row.shape:
                raise ValueError(
                    f"layer {layer}: {row.size} experts in {file}, {total.size} before"
                )
            total += row
    return dict(sorted(totals.items()))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "counts",
        nargs="+",
        help="TPU_MOE_ROUTING_COUNTS_DIR directories or routing counts files",
    )
    parser.add_argument("out", help="placement table to write (.json)")
    parser.add_argument("--ep-size", type=int, required=True)
    args = parser.parse_args(argv)
    if args.ep_size <= 0:
        raise ValueError(f"--ep-size must be positive, not {args.ep_size}")
    counts = load_counts(args.counts)
    if not counts:
        raise ValueError(f"{args.counts}: the routing counts name no layer")
    sizes = {row.size for row in counts.values()}
    if len(sizes) > 1:
        raise ValueError(f"layers have {sorted(sizes)} experts; a table holds one")
    # Every token routes through every MoE layer: a layer without counts was
    # not captured.
    empty = [layer for layer, row in counts.items() if not row.any()]
    if empty:
        raise ValueError(
            f"no routes counted for {len(empty)} of {len(counts)} layers "
            f"(layer {empty[0]} first)"
        )
    (num_experts,) = sizes
    per_rank = num_experts // args.ep_size
    layers = {}
    for layer, row in counts.items():
        ranks = balance(row, args.ep_size)
        layers[str(layer)] = ranks
        balanced = np.array([row[held].sum() for held in ranks])
        linear = row.reshape(args.ep_size, per_rank).sum(1)
        mean = balanced.mean()
        print(
            f"layer {layer}: busiest rank / mean routes {linear.max() / mean:.3f} "
            f"linear -> {balanced.max() / mean:.3f} balanced"
        )
    table = {"experts": num_experts, "shards": args.ep_size, "layers": layers}
    with open(args.out, "w") as f:
        json.dump(table, f)
    print(f"wrote {args.out}: {len(layers)} layers, EP {args.ep_size}")


if __name__ == "__main__":
    main()
