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
"""The "group_extent" deal (share_order.share_deal) compiled, with the same
result on every input.

The steps are share_order.share_deal's, in its order: the requests longest
first (equal keys in batch order); for each count of groups, the groups
(consecutive pairs from the longest, then single requests) and the bisection
over the integers for the least bound at which the greedy pack fits them, the
first count with the least bound kept; then the walk of moves and swaps
between shares, each sweep making the least move (larger share's keys, then
request, partner, share) of the first share, most keys first, that has one
keeping both shares' group work within the bound. numba compiles them (`warm`,
at bind); before that, or without numba, the deal is share_order.share_deal
itself. tests/runner/test_mk_share_deal.py holds the two equal, order and
bounds, on the captures' live sets, their partial steps and random steps, and
the builder's module where a serving-roofline tree is given.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence

import numpy as np

from vllm_torchtpu.runner import share_order as SO

# The compiled deal, over owned keys and over scanned keys (None before
# `warm`, or where numba is missing).
_KERNEL = None
_KERNEL_KEYS = None


def _kernels():
    """The deal's numba kernels (numba is the runner's own dependency, as
    for the n-gram proposer)."""
    njit = importlib.import_module("numba").njit

    @njit(cache=False)
    def pack(lead, size, g, bound, ireq, S, share_of, taken):
        """share_order._pack over the groups' longer requests' keys `lead`
        and sizes `size`: whether every group finds a share, each group's
        share in `share_of`. A share holding ireq requests takes no group."""
        for i in range(g):
            taken[i] = 0
        out = 0
        for a in range(g):
            if taken[a]:
                continue
            if out == S:
                return False
            taken[a] = 1
            w, ns = lead[a], size[a]
            if w > bound or ns > ireq:
                return False
            share_of[a] = out
            for b in range(a + 1, g):
                if ns >= ireq:
                    break
                if taken[b]:
                    continue
                if ns + size[b] <= ireq and w + lead[b] <= bound:
                    taken[b] = 1
                    share_of[b] = out
                    ns += size[b]
                    w += lead[b]
            out += 1
        return True

    @njit(cache=False)
    def work_with(ks, mem, cnt, s, drop, add, tmp):
        """share_order.group_work of share `s` less member `drop` and with
        member `add` (-1: none): each pair's first request (longest first)."""
        m = 0
        for i in range(cnt[s]):
            v = mem[s, i]
            if v != drop:
                tmp[m] = v
                m += 1
        if add >= 0:
            j = m
            while j > 0 and tmp[j - 1] > add:
                tmp[j] = tmp[j - 1]
                j -= 1
            tmp[j] = add
            m += 1
        w = 0
        for i in range(0, m, 2):
            w += ks[tmp[i]]
        return w

    @njit(cache=False)
    def set_share(ks, mem, cnt, kv, s, drop, add):
        """Share `s` less member `drop` and with member `add` (-1: none), in
        index order, and its keys."""
        m = 0
        for i in range(cnt[s]):
            v = mem[s, i]
            if v != drop:
                mem[s, m] = v
                m += 1
        if add >= 0:
            j = m
            while j > 0 and mem[s, j - 1] > add:
                mem[s, j] = mem[s, j - 1]
                j -= 1
            mem[s, j] = add
            m += 1
        cnt[s] = m
        k = 0
        for i in range(m):
            k += ks[mem[s, i]]
        kv[s] = k

    @njit(cache=False)
    def less(a0, a1, a2, a3, b0, b1, b2, b3):
        if a0 != b0:
            return a0 < b0
        if a1 != b1:
            return a1 < b1
        if a2 != b2:
            return a2 < b2
        return a3 < b3

    @njit(cache=False)
    def deal(ow, ireq, S):
        n = ow.shape[0]
        # (a stable sort: equal keys in batch order)
        seq = np.arange(n)
        for i in range(1, n):
            v = seq[i]
            j = i - 1
            while j >= 0 and ow[seq[j]] < ow[v]:
                seq[j + 1] = seq[j]
                j -= 1
            seq[j + 1] = v
        ks = np.empty(n, np.int64)
        for i in range(n):
            ks[i] = ow[seq[i]]
        lead = np.empty(n, np.int64)
        size = np.empty(n, np.int64)
        share_of = np.empty(n, np.int64)
        best_of = np.empty(n, np.int64)
        taken = np.empty(n, np.int64)
        best_lo, best_g = 0, -1
        for g in range((n + 1) // 2, min(n, S * ((ireq + 1) // 2)) + 1):
            pairs = n - g
            hi = 0
            for i in range(g):
                if i < pairs:
                    lead[i], size[i] = ks[2 * i], 2
                else:
                    lead[i], size[i] = ks[i + pairs], 1
                hi += lead[i]
            lo = ks[0]
            if not pack(lead, size, g, hi, ireq, S, share_of, taken):
                continue
            while lo < hi:
                mid = (lo + hi) // 2
                if pack(lead, size, g, mid, ireq, S, share_of, taken):
                    hi = mid
                else:
                    lo = mid + 1
            if best_g < 0 or lo < best_lo:
                pack(lead, size, g, lo, ireq, S, share_of, taken)
                best_lo, best_g = lo, g
                for i in range(g):
                    best_of[i] = share_of[i]
        bound = best_lo
        mem = np.full((S, ireq + 1), -1, np.int64)
        cnt = np.zeros(S, np.int64)
        kv = np.zeros(S, np.int64)
        pairs = n - best_g
        for i in range(best_g):
            s = best_of[i]
            if i < pairs:
                set_share(ks, mem, cnt, kv, s, -1, 2 * i)
                set_share(ks, mem, cnt, kv, s, -1, 2 * i + 1)
            else:
                set_share(ks, mem, cnt, kv, s, -1, i + pairs)
        tmp = np.empty(ireq + 2, np.int64)
        porder = np.empty(S, np.int64)
        while True:
            # (the shares, most keys first, equal keys in share order)
            for i in range(S):
                porder[i] = i
            for i in range(1, S):
                v = porder[i]
                j = i - 1
                while j >= 0 and kv[porder[j]] < kv[v]:
                    porder[j + 1] = porder[j]
                    j -= 1
                porder[j + 1] = v
            moved = False
            for pi in range(S):
                P = porder[pi]
                kP = kv[P]
                have = False
                bb, bx, by, bq = 0, 0, 0, 0
                for Q in range(S):
                    kQ = kv[Q]
                    if Q == P or kQ > kP or (kQ == kP and Q < P):
                        continue
                    for xi in range(cnt[P]):
                        x = mem[P, xi]
                        kx = ks[x]
                        for yi in range(-1, cnt[Q]):
                            if yi < 0:
                                if cnt[Q] >= ireq:
                                    continue
                                y, dy = -1, 0
                            else:
                                y = mem[Q, yi]
                                if ks[y] >= kx:
                                    continue
                                dy = ks[y]
                            big = max(kP - kx + dy, kQ + kx - dy)
                            if big >= kP:
                                continue
                            if have and not less(big, x, y, Q, bb, bx, by, bq):
                                continue
                            if (
                                work_with(ks, mem, cnt, P, x, y, tmp) <= bound
                                and work_with(ks, mem, cnt, Q, y, x, tmp) <= bound
                            ):
                                have = True
                                bb, bx, by, bq = big, x, y, Q
                if have:
                    set_share(ks, mem, cnt, kv, P, bx, by)
                    set_share(ks, mem, cnt, kv, bq, by, bx)
                    moved = True
                    break
            if not moved:
                break
        # (the shares that hold requests, by their longest request, then
        # the empty ones)
        live = 0
        for s in range(S):
            if cnt[s] > 0:
                porder[live] = s
                live += 1
        for i in range(1, live):
            v = porder[i]
            j = i - 1
            while j >= 0 and mem[porder[j], 0] > mem[v, 0]:
                porder[j + 1] = porder[j]
                j -= 1
            porder[j + 1] = v
        order = np.empty(n, np.int64)
        bounds = np.zeros(S + 1, np.int64)
        k = 0
        for p in range(S):
            bounds[p + 1] = bounds[p]
            if p < live:
                s = porder[p]
                for i in range(cnt[s]):
                    order[k] = seq[mem[s, i]]
                    k += 1
                bounds[p + 1] += cnt[s]
        return order, bounds

    @njit(cache=False)
    def deal_keys(keys, world, il, ireq, S):
        """`deal` over each request's owned keys on the busiest member
        (share_order.owned_keys) of its scanned keys `keys`."""
        cyc = max(1, world) * il
        ow = np.empty(keys.shape[0], np.int64)
        for i in range(keys.shape[0]):
            ow[i] = keys[i] // cyc * il + min(keys[i] % cyc, il)
        return deal(ow, ireq, S)

    return deal, deal_keys


def warm() -> bool:
    """Compiles the deal (seconds, once a process: at bind, off the step's
    path); False where numba is missing, the deal then share_order's."""
    global _KERNEL, _KERNEL_KEYS
    if _KERNEL is not None:
        return True
    try:
        kernel, kernel_keys = _kernels()
    except ImportError:
        return False
    kernel(np.array([5, 3, 9], np.int64), 2, 2)
    kernel_keys(np.array([5, 3, 9], np.int64), 4, 4, 2, 2)
    _KERNEL, _KERNEL_KEYS = kernel, kernel_keys
    return True


def compiled() -> bool:
    """Whether the deal runs compiled (`warm` done)."""
    return _KERNEL is not None


def share_deal(
    owned: Sequence[int], ireq: int, shares: int
) -> tuple[list[int], list[int]]:
    """share_order.share_deal: the live requests dealt over `shares` share
    ranks by group work, (order, bounds). The compiled kernel takes the steps
    that have requests; share_order raises on the rest as its own."""
    n, ireq, S = len(owned), int(ireq), int(shares)
    if _KERNEL is None or ireq <= 0 or S <= 0 or n > ireq * S or n == 0:
        return SO.share_deal(owned, ireq, S)
    order, bounds = _KERNEL(np.asarray(owned, np.int64), ireq, S)
    return order.tolist(), bounds.tolist()


def deal_keys(
    keys: Sequence[int], world: int, il: int, ireq: int, shares: int
) -> tuple[list[int], list[int]]:
    """share_order.deal("group_extent", keys, ...): `share_deal` over each
    request's owned keys of its scanned keys `keys` (share_order.owned_keys
    at a DCP group of `world`, `il` positions a turn)."""
    n, ireq, S = len(keys), int(ireq), int(shares)
    if _KERNEL_KEYS is None or ireq <= 0 or S <= 0 or n > ireq * S or n == 0:
        return SO.deal(
            SO.RULE_GROUPS, keys, kg=1, world=world, il=il, ireq=ireq, shares=S
        )
    order, bounds = _KERNEL_KEYS(
        np.asarray(keys, np.int64), int(world), int(il), ireq, S
    )
    return order.tolist(), bounds.tolist()
