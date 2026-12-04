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
"""Batched Stage-3 destination admission over the TP CPU group.

A ``_submit_stage3_loads`` pass admits parked loads (oldest first) and then the
step's new loads. Without batching, each load runs its own TP CPU collectives:
one MIN all-reduce of the staging free map to reserve pages free on every rank,
plus one MAX all-reduce of the expiry flag when a load does not fit.

``prepare`` replaces those per-load collectives with a single MIN all-reduce of
``concat(free_map, 1 - expired_flags)``. Each load is then decided locally in
the same order using the reduced map (zeroing allocated pages in place as each
load reserves) and the reduced not-expired flags (``MIN(1 - expired) == 1 -
MAX(expired)``). No collective runs when there are no candidates or when the
group has a single rank.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


class BatchedAdmission:
    """One pass's admission decisions, made locally after the single collective."""

    def __init__(
        self,
        reduced_free: torch.Tensor | None,
        not_expired: dict[str, bool],
        deadlines: dict[str, float],
        collectives: int,
    ) -> None:
        self.reduced_free = reduced_free
        self.not_expired = not_expired
        self.deadlines = deadlines
        self.collectives = collectives
        self.available = (
            int(torch.count_nonzero(reduced_free)) if reduced_free is not None else 0
        )

    def __contains__(self, dest: str) -> bool:
        return dest in self.not_expired

    def reserve(
        self,
        dest: str,
        meta: Any,
        reserve_fn: Callable[[Any, torch.Tensor | None], bool],
        pages_needed_fn: Callable[[Any], int] | None = None,
    ) -> bool:
        """Reserve from the reduced free map without a collective.

        ``reserve_fn(meta, reduced_free)`` allocates from (and zeroes in) the
        reduced map; when ``reduced_free`` is None it decides alone.
        ``pages_needed_fn`` short-circuits when fewer pages remain than needed.
        """
        del dest
        if (
            self.reduced_free is not None
            and pages_needed_fn is not None
            and pages_needed_fn(meta) > self.available
        ):
            return False
        ok = bool(reserve_fn(meta, self.reduced_free))
        if self.reduced_free is not None and ok:
            self.available = int(torch.count_nonzero(self.reduced_free))
        return ok

    def expired(
        self,
        dest: str,
        meta: Any,
        waits: dict[str, tuple[Any, float]],
        on_expired: Callable[[str], None] | None = None,
    ) -> bool:
        """Record a parked load's deadline and drop it if any rank expired."""
        waits[dest] = (meta, self.deadlines[dest])
        expired = not self.not_expired[dest]
        if expired:
            waits.pop(dest, None)
            if on_expired is not None:
                on_expired(dest)
        return expired


def prepare(
    candidates: Sequence[tuple[str, Any]],
    local_free: torch.Tensor | None,
    waits: dict[str, tuple[Any, float]],
    budget_s: float,
    now: float,
    group: Any,
    wait_hook: Callable[[], bool] | None = None,
) -> BatchedAdmission:
    """Run one MIN all-reduce of ``local_free`` and candidate not-expired flags.

    ``wait_hook`` (VLLM_TPU_KVL_INWAIT): issues the same collective
    asynchronously; while it has not completed, ``wait_hook()`` runs one unit
    of caller host work (returning False when none remains), then waits for the
    collective. Every rank issues the same collective at the same point.
    """
    deadlines: dict[str, float] = {}
    flags = []
    for dest, _ in candidates:
        entry = waits.get(dest)
        deadline = entry[1] if entry is not None else now + budget_s
        deadlines[dest] = deadline
        flags.append(0 if now >= deadline else 1)
    parts = []
    if local_free is not None:
        parts.append(local_free.to(torch.int32).clone())
    parts.append(torch.tensor(flags, dtype=torch.int32))
    payload = torch.cat(parts) if len(parts) > 1 else parts[0]
    collectives = 0
    world_size = int(group.world_size) if group is not None else 1
    if candidates and world_size > 1 and payload.numel():
        import torch.distributed as dist

        if wait_hook is None:
            dist.all_reduce(payload, op=dist.ReduceOp.MIN, group=group.cpu_group)
        else:
            work = dist.all_reduce(
                payload, op=dist.ReduceOp.MIN, group=group.cpu_group, async_op=True
            )
            while not work.is_completed() and wait_hook():
                pass
            work.wait()
        collectives = 1
    n_free = 0 if local_free is None else int(local_free.numel())
    reduced_free = (
        payload[:n_free].to(local_free.dtype) if local_free is not None else None
    )
    reduced_flags = payload[n_free:].tolist()
    not_expired = {dest: bool(f) for (dest, _), f in zip(candidates, reduced_flags)}
    return BatchedAdmission(reduced_free, not_expired, deadlines, collectives)


def all_staged(staged: bool, group: Any, one_reduce: bool) -> bool:
    """Whether every rank of ``group`` staged its submit task for a load.

    When ``one_reduce`` is True, runs a single int32 MIN all-reduce over
    ``group.cpu_group`` instead of ``all_gather_object`` (which pickles flags
    and runs two collectives).
    """
    import torch.distributed as dist

    if one_reduce:
        flag = torch.tensor([1 if staged else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
        return bool(flag.item())
    ready: list[bool | None] = [None] * int(group.world_size)
    dist.all_gather_object(ready, staged, group=group.cpu_group)
    return all(ready)
