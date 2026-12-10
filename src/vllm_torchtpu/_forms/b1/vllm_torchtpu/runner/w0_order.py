"""q38 W0: a context-balanced batch order over the program's request shards.

The stored program splits a step's request slots into ``parts`` contiguous
shards by slot position (Compare's ``qsa_step.index_bounds``): shard p holds
slots [p x S / parts, (p + 1) x S / parts) of the program's S slots, so with
n live requests in the batch's dense prefix shard p holds
``clamp(n - p x S / parts, 0, S / parts)`` of them, and the step waits for the
shard with the most keys. ``balance`` gives the swaps of batch rows that move
requests between shards until the largest shard load (the sum of its
requests' weights, their contexts) cannot drop by one more swap: each round
swaps the pair (one request of the heaviest shard, one of the lightest) that
brings the two loads nearest each other. A swap exchanges two whole requests,
so every request keeps its rows together, each shard keeps its request count
and only the shard a request lies in changes. Starting from the current order
keeps the swaps few once the batch is balanced (the order persists from step
to step in the runner's input batch).
"""

from __future__ import annotations

import numpy as np


def shard_counts(n: int, slots: int, parts: int) -> list[int]:
    """The live requests each of ``parts`` contiguous shards of ``slots``
    request slots holds when ``n`` live requests fill the first slots."""
    if parts < 1 or slots % parts:
        raise ValueError(f"{slots} request slots do not split into {parts} shards")
    size = slots // parts
    return [max(0, min(size, n - p * size)) for p in range(parts)]


def shard_loads(weights, slots: int, parts: int) -> list[int]:
    """Each shard's load: the sum of its requests' weights (batch order)."""
    w = [int(x) for x in weights]
    counts = shard_counts(len(w), slots, parts)
    out, at = [], 0
    for c in counts:
        out.append(sum(w[at : at + c]))
        at += c
    return out


def balance(
    weights, slots: int, parts: int, max_rounds: int | None = None
) -> list[tuple[int, int]]:
    """The batch-row swaps (i, j), applied in order, that balance the
    shards' loads (module docstring). ``weights``: each live request's weight
    in batch order (its context)."""
    w = np.asarray([int(x) for x in weights], np.int64)
    n = int(w.size)
    counts = shard_counts(n, slots, parts)
    starts = np.cumsum([0, *counts])
    members = [list(range(int(starts[p]), int(starts[p + 1]))) for p in range(parts)]
    occupied = [p for p in range(parts) if counts[p]]
    if len(occupied) < 2:
        return []
    swaps: list[tuple[int, int]] = []
    rounds = n * parts if max_rounds is None else max_rounds
    for _ in range(rounds):
        loads = {p: int(w[members[p]].sum()) for p in occupied}
        hi = max(occupied, key=lambda p: (loads[p], -p))
        lo = min(occupied, key=lambda p: (loads[p], p))
        gap = loads[hi] - loads[lo]
        if gap <= 0:
            break
        a = np.asarray(members[hi])
        b = np.asarray(members[lo])
        # Moving delta = w[a] - w[b] from hi to lo leaves the pair's loads at
        # gap - 2 delta apart; a swap helps when 0 < delta < gap.
        delta = w[a][:, None] - w[b][None, :]
        after = np.abs(gap - 2 * delta)
        after = np.where((delta > 0) & (delta < gap), after, np.iinfo(np.int64).max)
        k = int(np.argmin(after))
        if after.flat[k] == np.iinfo(np.int64).max:
            break
        ia, ib = divmod(k, len(b))
        i, j = int(a[ia]), int(b[ib])
        w[i], w[j] = w[j], w[i]
        swaps.append((min(i, j), max(i, j)))
    return swaps


class OrderCounts:
    """A leg's batch-order counts: the steps balanced and the ones whose order
    changed, the swaps (sum, most in a step), the busiest shard's contexts
    summed over the steps before and after, and the host time a step took
    (the last ``KEPT`` steps)."""

    KEPT = 4096

    def __init__(self, parts: int) -> None:
        import collections

        self.parts = parts
        self.steps = 0
        self.reordered = 0
        self.swaps = 0
        self.swaps_max = 0
        self.busiest_before = 0
        self.busiest_after = 0
        self.ns = collections.deque(maxlen=self.KEPT)

    def add(self, before, after, swaps: int, ns: int) -> None:
        self.steps += 1
        self.reordered += swaps > 0
        self.swaps += swaps
        self.swaps_max = max(self.swaps_max, swaps)
        self.busiest_before += max(before, default=0)
        self.busiest_after += max(after, default=0)
        self.ns.append(ns)

    def line(self) -> str:
        per = max(self.steps, 1)
        cut = (
            (self.busiest_before - self.busiest_after) / self.busiest_before * 100
            if self.busiest_before
            else 0.0
        )
        us = np.asarray(self.ns, np.float64) / 1e3
        times = (
            f"p50 {np.percentile(us, 50):.1f} p99 {np.percentile(us, 99):.1f} max "
            f"{us.max():.1f} us over the last {us.size} steps"
            if us.size
            else "none"
        )
        return (
            f"{self.parts} shards; steps balanced {self.steps}, reordered "
            f"{self.reordered}; swaps {self.swaps} (most in a step "
            f"{self.swaps_max}); the busiest shard's contexts a step mean "
            f"{self.busiest_before / per:.0f} before, {self.busiest_after / per:.0f} "
            f"after ({cut:.2f}% less); host time a step {times}"
        )
