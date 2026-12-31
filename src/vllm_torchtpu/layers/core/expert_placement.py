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
"""Static expert placement for expert parallelism, balanced on routing counts.

Linear placement puts expert ``e`` on EP rank ``e // local_num_experts``.
Real routing sends many more routes to some experts than to others, and the
EP rank holding the busiest experts sets the pace of every MoE layer.

A placement maps each logical expert to a physical slot; slot ``s`` lives on
EP rank ``s // local_num_experts``, so the expert parallel layout in slot
space is still linear. ``balance`` fills the ranks largest count first, each
expert onto the rank with the smallest count so far that has a free slot,
the same greedy packing as vLLM EPLB's ``balanced_packing``.

A placement file (.npz) holds ``slots`` [layers, experts] (int32, each row a
permutation of the expert ids), ``layer_names`` [layers] (the MoE layers the
rows apply to) and ``ep_size`` (the EP size the rows were balanced for).
Build one from recorded routing counts:

1. Serve representative traffic with ``TPU_MOE_ROUTING_COUNTS_DIR=DIR``.
2. Balance them for the target EP size (numpy only):

       python3 src/vllm_torchtpu/layers/core/expert_placement.py DIR OUT.npz \
           --ep-size 8

3. Serve with ``TPU_MOE_EXPERT_PLACEMENT=OUT.npz`` on every host.
"""

import argparse
import glob
import os
import sys

import numpy as np

# Routing counts files: <TPU_MOE_ROUTING_COUNTS_DIR>/routing-counts-*.npz.
COUNTS_PREFIX = "routing-counts-"


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")


def balance(counts: np.ndarray, ep_size: int) -> np.ndarray:
    """Slot of each logical expert [E] (int32) for one layer's ``counts`` [E].

    Each rank gets ``E // ep_size`` experts, kept in logical order within the
    rank. Ties go to the lower expert id and the lower rank.
    """
    counts = np.asarray(counts, dtype=np.float64)
    num_experts = counts.shape[0]
    if ep_size <= 0 or num_experts % ep_size:
        raise ValueError(f"{num_experts} experts do not split over {ep_size} ranks")
    local = num_experts // ep_size
    load = np.zeros(ep_size)
    free = np.full(ep_size, local)
    rank = np.empty(num_experts, dtype=np.int64)
    for e in np.argsort(-counts, kind="stable"):
        open_ranks = np.flatnonzero(free)
        r = open_ranks[np.argmin(load[open_ranks])]
        rank[e] = r
        load[r] += counts[e]
        free[r] -= 1
    slots = np.empty(num_experts, dtype=np.int32)
    for r in range(ep_size):
        experts = np.flatnonzero(rank == r)
        slots[experts] = r * local + np.arange(local)
    return slots


def balance_with_replicas(
    counts: np.ndarray, ep_size: int, extra_per_rank: int = 0
) -> tuple[np.ndarray, np.ndarray, int]:
    """Balanced placement with ``extra_per_rank`` hot-expert replicas per rank.

    Returns ``(slot_table [E, max_reps], rep_counts [E], num_slots)`` where
    ``num_slots = ep_size * (E // ep_size + extra_per_rank)``, every replica of
    a logical expert resides on a distinct EP rank, and unused entries in
    ``slot_table`` are ``-1``.
    """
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
        # Rare swap: find an open rank r_open and a full rank r_swap holding
        # some x not on r_open where r_swap does not hold e.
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

    max_reps = int(reps.max())
    slot_table = np.full((num_experts, max_reps), -1, dtype=np.int32)
    cur = np.zeros(num_experts, dtype=np.int32)
    for r in range(ep_size):
        held[r].sort()
        for j, e in enumerate(held[r]):
            slot_table[e, cur[e]] = r * local + j
            cur[e] += 1
    return slot_table, reps, num_slots


def validate(slots: np.ndarray, layer_names, ep_size: int) -> None:
    slots = np.asarray(slots)
    if slots.ndim != 2 or len(layer_names) != slots.shape[0]:
        raise ValueError("slots must be [layers, experts] with one name per layer")
    num_experts = slots.shape[1]
    if ep_size <= 0 or num_experts % ep_size:
        raise ValueError(f"{num_experts} experts do not split over {ep_size} ranks")
    expected = np.arange(num_experts)
    for name, row in zip(layer_names, slots):
        if not np.array_equal(np.sort(row), expected):
            raise ValueError(f"{name}: slots are not a permutation of the experts")
    if len(set(layer_names)) != len(layer_names):
        raise ValueError("layer names repeat")


def validate_replicas(
    slot_table: np.ndarray,
    rep_counts: np.ndarray,
    layer_names,
    ep_size: int,
    num_slots: int,
) -> None:
    slot_table = np.asarray(slot_table)
    rep_counts = np.asarray(rep_counts)
    if (
        slot_table.ndim != 3
        or rep_counts.ndim != 2
        or slot_table.shape[:2] != rep_counts.shape
        or len(layer_names) != slot_table.shape[0]
    ):
        raise ValueError(
            "slot_table must be [L, E, R] matching rep_counts [L, E] and "
            "layer_names [L]"
        )
    if len(set(layer_names)) != len(layer_names):
        raise ValueError("layer names repeat")
    num_experts, max_reps = slot_table.shape[1], slot_table.shape[2]
    if ep_size <= 0 or num_slots <= num_experts or num_slots % ep_size:
        raise ValueError(
            f"invalid replica layout: num_slots={num_slots}, "
            f"experts={num_experts}, ep_size={ep_size}"
        )
    local = num_slots // ep_size
    expected_slots = np.arange(num_slots, dtype=np.int32)
    for name, tbl, reps in zip(layer_names, slot_table, rep_counts):
        active = []
        for e in range(num_experts):
            k = int(reps[e])
            if k < 1 or k > max_reps or k > ep_size:
                raise ValueError(f"{name}: expert {e} has invalid rep_count {k}")
            s_e = tbl[e, :k]
            if np.any(s_e < 0) or np.any(s_e >= num_slots):
                raise ValueError(f"{name}: expert {e} has out-of-range slot {s_e}")
            ranks = s_e // local
            if len(set(int(r) for r in ranks)) != k:
                raise ValueError(f"{name}: expert {e} has duplicate rank in {s_e}")
            if np.any(tbl[e, k:] != -1):
                raise ValueError(f"{name}: expert {e} padding must be -1")
            active.extend(int(s) for s in s_e)
        if not np.array_equal(
            np.sort(np.asarray(active, dtype=np.int32)), expected_slots
        ):
            raise ValueError(f"{name}: replica slots do not cover 0..{num_slots - 1}")


def save_replicas(
    path: str,
    slot_table: np.ndarray,
    rep_counts: np.ndarray,
    layer_names,
    ep_size: int,
    num_slots: int,
) -> None:
    validate_replicas(slot_table, rep_counts, layer_names, ep_size, num_slots)
    slot_table = np.asarray(slot_table, dtype=np.int32)
    rep_counts = np.asarray(rep_counts, dtype=np.int32)
    np.savez(
        path,
        slots=slot_table[:, :, 0],
        slot_table=slot_table,
        rep_counts=rep_counts,
        layer_names=np.asarray(list(layer_names)),
        ep_size=np.int64(ep_size),
        num_slots=np.int64(num_slots),
    )


def save(path: str, slots: np.ndarray, layer_names, ep_size: int) -> None:
    validate(slots, layer_names, ep_size)
    np.savez(
        path,
        slots=np.asarray(slots, dtype=np.int32),
        layer_names=np.asarray(list(layer_names)),
        ep_size=np.int64(ep_size),
    )


def load_full(
    path: str,
) -> tuple[
    dict[str, np.ndarray],
    int,
    dict[str, tuple[np.ndarray, np.ndarray]] | None,
    int | None,
]:
    """Load perm-only or replica placement .npz."""
    with np.load(path) as data:
        names = [str(n) for n in data["layer_names"]]
        ep_size = int(data["ep_size"])
        if "slot_table" in data:
            slot_table = data["slot_table"].astype(np.int32)
            rep_counts = data["rep_counts"].astype(np.int32)
            num_slots = int(data["num_slots"])
            validate_replicas(slot_table, rep_counts, names, ep_size, num_slots)
            slots_first = {n: slot_table[i, :, 0] for i, n in enumerate(names)}
            replicas = {n: (slot_table[i], rep_counts[i]) for i, n in enumerate(names)}
            return slots_first, ep_size, replicas, num_slots
        slots = data["slots"].astype(np.int32)
    validate(slots, names, ep_size)
    return dict(zip(names, slots)), ep_size, None, None


def load(path: str) -> tuple[dict[str, np.ndarray], int]:
    """``({layer name: slots [E]}, ep_size)`` from a placement file."""
    with np.load(path) as data:
        slots = data["slots"].astype(np.int32)
        names = [str(n) for n in data["layer_names"]]
        ep_size = int(data["ep_size"])
    validate(slots, names, ep_size)
    return dict(zip(names, slots)), ep_size


def save_counts(path: str, counts: np.ndarray, layer_names) -> None:
    """Write a routing counts file atomically via temp file + os.replace."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(
            f,
            counts=np.asarray(counts, dtype=np.int64),
            layer_names=np.asarray(list(layer_names)),
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_counts(paths) -> tuple[np.ndarray, list[str]]:
    """Routing counts [layers, experts] and layer names, summed by name."""
    files = []
    for path in paths:
        if not os.path.isdir(path):
            files.append(path)
            continue
        found = sorted(glob.glob(os.path.join(path, COUNTS_PREFIX + "*.npz")))
        if not found:
            raise ValueError(f"{path}: no {COUNTS_PREFIX}*.npz files")
        files += found
    totals: dict[str, np.ndarray] = {}
    for file in files:
        try:
            with np.load(file) as data:
                names, rows = list(data["layer_names"]), data["counts"]
        except Exception as e:
            raise ValueError(f"{file}: not a routing counts file ({e})") from e
        for name, row in zip(names, rows):
            row = np.asarray(row, dtype=np.int64)
            total = totals.setdefault(str(name), np.zeros_like(row))
            if total.shape != row.shape:
                raise ValueError(
                    f"{name}: {row.size} experts in {file}, {total.size} before"
                )
            total += row
    names = list(totals)
    return np.stack([totals[name] for name in names]), names


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "counts",
        nargs="+",
        help="TPU_MOE_ROUTING_COUNTS_DIR directories or routing counts files",
    )
    parser.add_argument("out", help="placement file to write (.npz)")
    parser.add_argument("--ep-size", type=int, required=True)
    parser.add_argument("--extra-per-rank", type=int, default=0)
    args = parser.parse_args(argv)
    counts, names = load_counts(args.counts)
    empty = [name for name, row in zip(names, counts) if not row.any()]
    if empty:
        raise ValueError(
            f"no routes counted for {len(empty)} of {len(names)} layers "
            f"({empty[0]} first)"
        )
    if args.extra_per_rank > 0:
        tables, reps_list = [], []
        num_slots = 0
        for row in counts:
            tbl, reps, ns = balance_with_replicas(
                row, args.ep_size, args.extra_per_rank
            )
            tables.append(tbl)
            reps_list.append(reps)
            num_slots = ns
        max_r = max(t.shape[1] for t in tables)
        slot_table = np.full((len(tables), counts.shape[1], max_r), -1, dtype=np.int32)
        for i, t in enumerate(tables):
            slot_table[i, :, : t.shape[1]] = t
        rep_counts = np.stack(reps_list).astype(np.int32)
        save_replicas(args.out, slot_table, rep_counts, names, args.ep_size, num_slots)
        local = num_slots // args.ep_size
        lin_local = counts.shape[1] // args.ep_size
        for name, row, tbl, reps in zip(names, counts, slot_table, rep_counts):
            per_rank = np.zeros(args.ep_size, dtype=np.float64)
            for e in range(counts.shape[1]):
                k = int(reps[e])
                for s in tbl[e, :k]:
                    per_rank[int(s) // local] += row[e] / k
            linear = row.reshape(args.ep_size, lin_local).sum(1)
            mean = per_rank.mean() or 1.0
            _emit(
                f"{name}: busiest rank / mean routes {linear.max() / mean:.3f} "
                f"linear -> {per_rank.max() / mean:.3f} balanced "
                f"(slots={num_slots}, max_reps={int(reps.max())})"
            )
        _emit(
            f"wrote {args.out}: {len(names)} layers, EP {args.ep_size}, "
            f"extra={args.extra_per_rank}, num_slots={num_slots}"
        )
        return
    slots = np.stack([balance(row, args.ep_size) for row in counts])
    save(args.out, slots, names, args.ep_size)
    local = counts.shape[1] // args.ep_size
    for name, row, placed in zip(names, counts, slots):
        per_rank = np.bincount(placed // local, weights=row, minlength=args.ep_size)
        linear = row.reshape(args.ep_size, local).sum(1)
        mean = per_rank.mean() or 1.0
        _emit(
            f"{name}: busiest rank / mean routes {linear.max() / mean:.3f} "
            f"linear -> {per_rank.max() / mean:.3f} balanced"
        )
    _emit(f"wrote {args.out}: {len(names)} layers, EP {args.ep_size}")


if __name__ == "__main__":
    main()
