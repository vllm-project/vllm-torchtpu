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
"""Placement planning for online expert load balancing (distributed/eplb.py).

Pure numpy and deterministic: every EP rank plans from the same all-reduced
loads and reaches the same placement without a further collective.

A layer has `ep` ranks of `slots` physical expert slots each; physical slot
`r * slots + j` is slot j of EP rank r. A placement is `phys2log`, the logical
expert held by each physical slot. Every logical expert has at least one slot;
with more slots than experts, the busiest experts hold several (replicas), and
the router splits an expert's tokens evenly over them.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


def replica_counts(load: np.ndarray, num_slots: int, max_replicas: int) -> np.ndarray:
    """Copies of each expert: one each, then every spare slot to the expert
    whose per-copy load is largest (ties to the lower id)."""
    num_experts = load.shape[0]
    reps = np.ones(num_experts, np.int64)
    heap = [(-float(load[e]), e) for e in range(num_experts)]
    heapq.heapify(heap)
    for _ in range(num_slots - num_experts):
        while True:
            _, e = heapq.heappop(heap)
            if reps[e] < max_replicas:
                break
        reps[e] += 1
        if reps[e] < max_replicas:
            heapq.heappush(heap, (-float(load[e]) / reps[e], e))
    return reps


def rank_loads(load: np.ndarray, phys2log: np.ndarray, ep: int) -> np.ndarray:
    """Routed load per rank when each expert's load splits evenly over its
    copies."""
    reps = np.bincount(phys2log, minlength=load.shape[0])
    per_slot = load[phys2log] / reps[phys2log]
    return per_slot.reshape(ep, -1).sum(1)


def _pack(load: np.ndarray, reps: np.ndarray, ep: int, slots: int) -> list[list[int]]:
    """Greedy LPT: copies by descending per-copy load, each to the lightest
    rank with a free slot, preferring ranks that do not hold the expert yet."""
    items = [
        (float(load[e]) / reps[e], e)
        for e in range(load.shape[0])
        for _ in range(reps[e])
    ]
    items.sort(key=lambda it: (-it[0], it[1]))
    packs: list[list[int]] = [[] for _ in range(ep)]
    totals = np.zeros(ep)
    for weight, e in items:
        open_ranks = [r for r in range(ep) if len(packs[r]) < slots]
        fresh = [r for r in open_ranks if e not in packs[r]]
        r = min(fresh or open_ranks, key=lambda r: (totals[r], r))
        packs[r].append(e)
        totals[r] += weight
    return packs


def _match(overlap: np.ndarray) -> np.ndarray:
    """rank_of_pack, greedily pairing the largest overlaps first (ties to the
    lower pack, then rank)."""
    n = overlap.shape[0]
    rank_of_pack = np.full(n, -1, np.int64)
    used = np.zeros(n, bool)
    for flat in np.argsort(-overlap.reshape(-1), kind="stable"):
        p, r = divmod(int(flat), n)
        if rank_of_pack[p] < 0 and not used[r]:
            rank_of_pack[p] = r
            used[r] = True
    return rank_of_pack


def plan_layer(
    load: np.ndarray,
    phys2log: np.ndarray,
    ep: int,
    max_replicas: int,
    min_gain: float,
) -> tuple[np.ndarray | None, float, float]:
    """A new placement for one layer from its logical load, or None to keep
    the current one, with the busiest rank's share of the mean load before
    and after.

    Experts stay in the slot they hold where the new placement keeps them on
    their rank, so an exchange moves only what changes rank.
    """
    num_slots = phys2log.shape[0]
    slots = num_slots // ep
    mean = float(load.sum()) / ep
    old_max = float(rank_loads(load, phys2log, ep).max())
    if mean <= 0:
        return None, 1.0, 1.0
    reps = replica_counts(load, num_slots, max_replicas)
    packs = _pack(load, reps, ep, slots)
    current = phys2log.reshape(ep, slots)
    overlap = np.array(
        [
            [len(set(pack) & set(current[r].tolist())) for r in range(ep)]
            for pack in packs
        ]
    )
    rank_of_pack = _match(overlap)
    new = np.full((ep, slots), -1, np.int64)
    for p, pack in enumerate(packs):
        r = rank_of_pack[p]
        todo = sorted(pack)
        for j in range(slots):
            e = int(current[r, j])
            if e in todo:
                new[r, j] = e
                todo.remove(e)
        free = [j for j in range(slots) if new[r, j] < 0]
        new[r, free] = todo
    new = new.reshape(-1)
    new_max = float(rank_loads(load, new, ep).max())
    if new_max > old_max * (1.0 - min_gain):
        return None, old_max / mean, old_max / mean
    return new, old_max / mean, new_max / mean


def replica_table(
    phys2log: np.ndarray, num_experts: int, max_replicas: int
) -> tuple[np.ndarray, np.ndarray]:
    """(log2phys [E, max_replicas], replica count [E]) for the router: copy k
    of expert e is physical slot log2phys[e, k]; unused entries repeat copy 0."""
    log2phys = np.zeros((num_experts, max_replicas), np.int32)
    count = np.zeros(num_experts, np.int32)
    for q, e in enumerate(phys2log.tolist()):
        log2phys[e, count[e]] = q
        count[e] += 1
    if (count == 0).any():
        raise ValueError(f"experts {np.flatnonzero(count == 0).tolist()} hold no slot")
    if (count > max_replicas).any():
        raise ValueError(f"an expert holds more than {max_replicas} slots")
    for e in range(num_experts):
        log2phys[e, count[e] :] = log2phys[e, 0]
    return log2phys, count


@dataclass(frozen=True)
class Exchange:
    """Per-rank operands of one ragged all-to-all that installs a placement,
    rows and peer columns in MESH order (the collective's peer index).

    Rank m gathers `send_idx[m]` from its slots into its send buffer, sends
    `send_sz[m, d]` rows from `in_off[m, d]` to peer d, which stores them at
    `out_off[m, d]` of its receive buffer (`recv_sz[d, m]` rows from m); then
    its new slot j is row `final_idx[m, j]` of [old slots; receive buffer].
    """

    send_idx: np.ndarray  # [ep, buf]
    in_off: np.ndarray  # [ep, ep]
    send_sz: np.ndarray  # [ep, ep]
    out_off: np.ndarray  # [ep, ep]
    recv_sz: np.ndarray  # [ep, ep]
    final_idx: np.ndarray  # [ep, slots]
    moved: int

    def operands(self, mesh_index: int) -> tuple[np.ndarray, ...]:
        return tuple(
            a[mesh_index].astype(np.int32)
            for a in (
                self.send_idx,
                self.in_off,
                self.send_sz,
                self.out_off,
                self.recv_sz,
                self.final_idx,
            )
        )


def plan_exchange(
    old: np.ndarray, new: np.ndarray, ep: int, buf: int, mesh_order: tuple[int, ...]
) -> Exchange | None:
    """The exchange taking placement `old` to `new`, or None when some rank
    would have to send more than `buf` slots.

    `mesh_order[m]` is the EP rank at mesh index m. A slot whose expert the
    rank already holds is copied locally; every other slot is received from
    a holder of the expert, the least-loaded sender first.
    """
    slots = old.shape[0] // ep
    mesh_of = np.empty(ep, np.int64)
    mesh_of[np.asarray(mesh_order)] = np.arange(ep)
    old_r = old.reshape(ep, slots)
    new_r = new.reshape(ep, slots)
    holders: dict[int, list[tuple[int, int]]] = {}
    for r in range(ep):
        for j in range(slots):
            holders.setdefault(int(old_r[r, j]), []).append((r, j))
    sent = np.zeros(ep, np.int64)
    # items[src mesh][dst mesh] = [(src slot, dst slot)], dst slots ascending
    items = [[[] for _ in range(ep)] for _ in range(ep)]
    final = np.zeros((ep, slots), np.int64)
    local = np.zeros((ep, slots), bool)
    for d in range(ep):
        mine = {int(e): j for j, e in reversed(list(enumerate(old_r[d])))}
        for j in range(slots):
            e = int(new_r[d, j])
            if e in mine:
                final[mesh_of[d], j] = mine[e]
                local[mesh_of[d], j] = True
                continue
            s, sj = min(holders[e], key=lambda h: (sent[h[0]], h[0], h[1]))
            sent[s] += 1
            items[mesh_of[s]][mesh_of[d]].append((sj, j))
    if sent.max(initial=0) > buf:
        return None
    send_sz = np.array(
        [[len(items[s][d]) for d in range(ep)] for s in range(ep)], np.int64
    )
    in_off = np.concatenate(
        [np.zeros((ep, 1), np.int64), np.cumsum(send_sz, 1)[:, :-1]], 1
    )
    out_off = np.concatenate(
        [np.zeros((1, ep), np.int64), np.cumsum(send_sz, 0)[:-1]], 0
    )
    send_idx = np.zeros((ep, buf), np.int64)
    for s in range(ep):
        row = [sj for d in range(ep) for sj, _ in items[s][d]]
        send_idx[s, : len(row)] = row
        for d in range(ep):
            for k, (_, j) in enumerate(items[s][d]):
                final[d, j] = slots + out_off[s, d] + k
    return Exchange(
        send_idx=send_idx,
        in_off=in_off,
        send_sz=send_sz,
        out_off=out_off,
        recv_sz=send_sz.T.copy(),
        final_idx=final,
        moved=int((~local).sum()),
    )


def simulate_exchange(slots_by_mesh: list[list], x: Exchange) -> list[list]:
    """Host model of the device exchange, on per-mesh-index lists of slot
    contents; for tests."""
    ep = len(slots_by_mesh)
    buf = x.send_idx.shape[1]
    recv = [[None] * buf for _ in range(ep)]
    for s in range(ep):
        send = [slots_by_mesh[s][i] for i in x.send_idx[s]]
        for d in range(ep):
            for k in range(x.send_sz[s, d]):
                recv[d][x.out_off[s, d] + k] = send[x.in_off[s, d] + k]
    return [
        [(slots_by_mesh[m] + recv[m])[i] for i in x.final_idx[m]] for m in range(ep)
    ]
