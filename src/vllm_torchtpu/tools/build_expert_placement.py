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

Its input is the files each DP engine and pipeline stage writes under
``--additional-config '{"tpu_moe_routing_counts_dir": DIR}'``,
``DIR/routing-counts-*.npz`` with ``counts`` [layers, experts] (routes to each
checkpoint expert) and ``layers`` [layers] (each row's table layer index)::

    python -m vllm_torchtpu.tools.build_expert_placement DIR -o placement.json \\
        --ep-size 32

TODO(yinlin09): remove once the vLLM pin reaches v0.35 and --enable-eplb runs on TPU.
"""

import argparse
import glob
import json
import os

import numpy as np

# Routing counts files: <DIR>/routing-counts-*.npz.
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


def balance(counts: np.ndarray, ep_size: int) -> list[list[list[int]]]:
    """Per layer of ``counts`` [layers, experts], per EP rank, the experts it
    holds in slot order: vLLM EPLB's ``balanced_packing`` of experts /
    ``ep_size`` to a rank, in ascending order within it."""
    from vllm.distributed.eplb.policy.default import DefaultEplbPolicy

    counts = np.asarray(counts)
    num_experts = counts.shape[1]
    if num_experts % ep_size:
        raise ValueError(f"{num_experts} experts do not split over {ep_size} ranks")
    rank, _ = DefaultEplbPolicy.balanced_packing(counts, ep_size)
    return [
        [np.flatnonzero(layer_rank == r).tolist() for r in range(ep_size)]
        for layer_rank in rank
    ]


def _balance_layer_with_replicas(
    counts: np.ndarray, ep_size: int, extra_per_rank: int
) -> list[list[int]]:
    """Balanced placement with ``extra_per_rank`` hot-expert replicas per rank."""
    counts = np.asarray(counts, dtype=np.float64)
    num_experts = counts.shape[0]
    if ep_size <= 0 or num_experts % ep_size:
        raise ValueError(f"{num_experts} experts do not split over {ep_size} ranks")
    if extra_per_rank < 0:
        raise ValueError(f"extra_per_rank must be >= 0, got {extra_per_rank}")
    local = num_experts // ep_size + extra_per_rank
    num_slots = ep_size * local
    reps = np.ones(num_experts, dtype=np.int32)
    for _ in range(num_slots - num_experts):
        cand = np.where(reps < ep_size, counts / reps, -1.0)
        e = int(np.argmax(cand))
        if cand[e] < 0:
            raise ValueError(
                f"cannot allocate {num_slots} unique-rank slots for {num_experts} "
                f"experts over EP {ep_size}"
            )
        reps[e] += 1

    items = sorted(
        (
            (counts[e] / reps[e], e)
            for e in range(num_experts)
            for _ in range(int(reps[e]))
        ),
        key=lambda t: (-t[0], t[1]),
    )
    load = np.zeros(ep_size, dtype=np.float64)
    held: list[list[int]] = [[] for _ in range(ep_size)]
    held_sets: list[set[int]] = [set() for _ in range(ep_size)]
    for w, e in items:
        cands = [
            r for r in range(ep_size) if len(held[r]) < local and e not in held_sets[r]
        ]
        if cands:
            r = min(cands, key=lambda r: (load[r], r))
            held[r].append(e)
            held_sets[r].add(e)
            load[r] += w
            continue
        open_ranks = [r for r in range(ep_size) if len(held[r]) < local]
        swapped = False
        for r_open in open_ranks:
            for r_swap in range(ep_size):
                if e in held_sets[r_swap]:
                    continue
                for x in held[r_swap]:
                    if x not in held_sets[r_open]:
                        wx = counts[x] / reps[x]
                        held[r_swap].remove(x)
                        held_sets[r_swap].remove(x)
                        held[r_swap].append(e)
                        held_sets[r_swap].add(e)
                        load[r_swap] += w - wx
                        held[r_open].append(x)
                        held_sets[r_open].add(x)
                        load[r_open] += wx
                        swapped = True
                        break
                if swapped:
                    break
            if swapped:
                break
        if not swapped:
            raise ValueError(
                f"failed to pack unique-rank replicas for expert {e} "
                f"(EP {ep_size}, local {local})"
            )
    for r in range(ep_size):
        held[r].sort()
    return held


def balance_with_replicas(
    counts: np.ndarray, ep_size: int, extra_per_rank: int = 0
) -> list[list[list[int]]]:
    """Per layer of ``counts`` [layers, experts], per EP rank expert lists
    with ``extra_per_rank`` hot-expert replicas per rank."""
    counts = np.asarray(counts)
    return [
        _balance_layer_with_replicas(row, ep_size, extra_per_rank) for row in counts
    ]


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
        if (
            layers.ndim != 1
            or not np.issubdtype(layers.dtype, np.integer)
            or (layers < 0).any()
        ):
            raise ValueError(
                f"{file}: layers must be a 1-D array of non-negative integers, "
                f"not {layers.dtype} of shape {layers.shape}"
            )
        if (
            rows.ndim != 2
            or len(rows) != len(layers)
            or not np.issubdtype(rows.dtype, np.integer)
            or (rows < 0).any()
        ):
            raise ValueError(
                f"{file}: counts must be a [{len(layers)}, experts] array of "
                f"non-negative integers, one row per layer, not {rows.dtype} of "
                f"shape {rows.shape}"
            )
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
        help="directories of routing-counts-*.npz files, or routing counts files",
    )
    parser.add_argument(
        "-o", "--output", required=True, help="placement table to write (.json)"
    )
    parser.add_argument("--ep-size", type=int, required=True)
    parser.add_argument(
        "--extra-per-rank",
        type=int,
        default=0,
        help="redundant hot-expert replica slots per EP rank (0 = permutation only)",
    )
    args = parser.parse_args(argv)
    if args.ep_size <= 0:
        raise ValueError(f"--ep-size must be positive, not {args.ep_size}")
    if args.extra_per_rank < 0:
        raise ValueError(
            f"--extra-per-rank must be non-negative, not {args.extra_per_rank}"
        )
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
    stacked = np.stack(list(counts.values()))
    if args.extra_per_rank > 0:
        placed = balance_with_replicas(stacked, args.ep_size, args.extra_per_rank)
    else:
        placed = balance(stacked, args.ep_size)
    layers = {}
    for (layer, row), ranks in zip(counts.items(), placed, strict=True):
        layers[str(layer)] = ranks
        linear = row.reshape(args.ep_size, per_rank).sum(1)
        if args.extra_per_rank > 0:
            reps = np.bincount(
                [e for held in ranks for e in held], minlength=num_experts
            )
            balanced = np.array([sum(row[e] / reps[e] for e in held) for held in ranks])
            mean = balanced.mean()
            num_slots = args.ep_size * (per_rank + args.extra_per_rank)
            print(
                f"layer {layer}: busiest rank / mean routes "
                f"{linear.max() / mean:.3f} linear -> "
                f"{balanced.max() / mean:.3f} balanced "
                f"(slots={num_slots}, max_reps={int(reps.max())})"
            )
        else:
            balanced = np.array([row[held].sum() for held in ranks])
            mean = balanced.mean()
            print(
                f"layer {layer}: busiest rank / mean routes "
                f"{linear.max() / mean:.3f} linear -> "
                f"{balanced.max() / mean:.3f} balanced"
            )
    table: dict[str, object] = {
        "experts": num_experts,
        "shards": args.ep_size,
        "layers": layers,
    }
    if args.extra_per_rank > 0:
        table["extra_per_rank"] = args.extra_per_rank
    with open(args.output, "w") as f:
        json.dump(table, f)
    extra_msg = (
        f", extra={args.extra_per_rank}, "
        f"slots={args.ep_size * (per_rank + args.extra_per_rank)}"
        if args.extra_per_rank > 0
        else ""
    )
    print(f"wrote {args.output}: {len(layers)} layers, EP {args.ep_size}{extra_msg}")


if __name__ == "__main__":
    main()
