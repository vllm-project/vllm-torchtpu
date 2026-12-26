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
    placed = balance(np.stack(list(counts.values())), args.ep_size)
    layers = {}
    for (layer, row), ranks in zip(counts.items(), placed, strict=True):
        layers[str(layer)] = ranks
        balanced = np.array([row[held].sum() for held in ranks])
        linear = row.reshape(args.ep_size, per_rank).sum(1)
        mean = balanced.mean()
        print(
            f"layer {layer}: busiest rank / mean routes {linear.max() / mean:.3f} "
            f"linear -> {balanced.max() / mean:.3f} balanced"
        )
    table = {"experts": num_experts, "shards": args.ep_size, "layers": layers}
    with open(args.output, "w") as f:
        json.dump(table, f)
    print(f"wrote {args.output}: {len(layers)} layers, EP {args.ep_size}")


if __name__ == "__main__":
    main()
