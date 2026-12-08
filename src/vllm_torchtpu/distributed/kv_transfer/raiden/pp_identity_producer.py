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
"""Per-worker state of a PP identity unit: defer, exchange, then register."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger

from . import pp_identity as ppi
from . import pp_identity_exchange as pex
from .pp_identity_staging import StagingLeases

logger = init_logger(__name__)

# (source stacks, token index) -> [stages, L, C, *page] per class from every stage.
Exchange = Callable[
    [tuple[torch.Tensor, torch.Tensor, torch.Tensor], np.ndarray],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]


@dataclasses.dataclass
class _Request:
    req_id: str
    uuid: int
    num_tokens: int
    block_ids: tuple[int, ...]
    meta: Any
    scheduled: bool = False
    exchanged: bool = False
    synced: bool = False
    registered: bool = False
    finished: bool = False
    dropped: bool = False
    lease: tuple[int, ...] | None = None


class PPIdentityUnit:
    """Fills one unit's staging pages for each published request, in lockstep."""

    def __init__(
        self,
        *,
        plan: pex.ExchangePlan,
        stage: int,
        stage_rank: int,
        stage_caches: Mapping[str, Any],
        staging: Mapping[str, Any],
        leases: StagingLeases,
        exchange: Exchange,
        sync: Callable[[], None],
        idx_template: torch.Tensor | None = None,
    ):
        self.plan = plan
        self.stage = stage
        self.stage_rank = stage_rank
        self.unit = ppi.emulated_unit(stage, stage_rank, plan.stage_dcp)
        self.stage_caches = stage_caches
        self.staging = staging
        self.leases = leases
        self.exchange = exchange
        self.sync = sync
        self.idx_template = idx_template
        self._requests: dict[tuple[str, int], _Request] = {}

    def pages(self, num_tokens: int) -> int:
        return ppi.request_pages(num_tokens, self.plan.page_tokens, self.plan.dst_dcp)

    def defer(self, req_id: str, uuid: int, num_tokens: int, block_ids, meta) -> None:
        """Records a published send; it registers once its exchange has landed."""
        key = (req_id, int(uuid))
        if key in self._requests:
            return
        if self._live(req_id) is not None:
            raise ValueError(f"{req_id} republished as uuid {uuid} before release")
        self._requests[key] = _Request(
            req_id=req_id,
            uuid=int(uuid),
            num_tokens=int(num_tokens),
            block_ids=tuple(int(b) for b in block_ids),
            meta=meta,
        )

    def after_step(self, schedule: Callable[[Callable[[], None]], None]) -> int:
        """Schedules every deferred request's exchange, in publish order."""
        count = 0
        for req in self._requests.values():
            if req.scheduled:
                continue
            req.scheduled = True
            schedule(lambda req=req: self._exchange(req))
            count += 1
        return count

    def _live(self, req_id: str) -> _Request | None:
        for (rid, _), req in self._requests.items():
            if rid == req_id and not req.dropped:
                return req
        return None

    @staticmethod
    def _lease_key(req: _Request) -> str:
        return f"{req.req_id}#{req.uuid}"

    def _exchange(self, req: _Request) -> None:
        """The collective part: every stage of the column runs it for every request."""
        pages = self.pages(req.num_tokens)
        req.lease = (
            None if req.dropped else self.leases.acquire(self._lease_key(req), pages)
        )
        if req.lease is None and not req.dropped:
            logger.error(
                "PP identity unit %d: no staging room for %s (%d pages, %d free); "
                "it joins the exchange but will not register",
                self.unit,
                req.req_id,
                pages,
                self.leases.free_blocks,
            )
        for chunk in range(pex.num_chunks(self.plan, req.num_tokens)):
            src, _ = pex.chunk_source_blocks(self.plan, req.block_ids, chunk)
            stacks = pex.source_stacks(
                self.plan, self.stage, self.stage_caches, src, self.idx_template
            )
            index = pex.chunk_token_index(
                self.plan, req.num_tokens, self.stage_rank, chunk
            )
            received = self.exchange(stacks, index)
            if req.lease is None or req.dropped:
                continue
            lo = chunk * self.plan.chunk_pages
            dst = req.lease[lo : lo + self.plan.chunk_pages]
            pex.scatter_to_staging(self.plan, self.staging, received, dst)
        req.exchanged = True
        if req.dropped or req.lease is None:
            self._forget(req)

    def landed(self) -> list[_Request]:
        """Exchanged requests not yet registered, synced so Raiden reads final bytes."""
        out = [
            r
            for r in self._requests.values()
            if r.exchanged and not r.registered and r.lease is not None
        ]
        if any(not r.synced for r in out):
            self.sync()
            for r in out:
                r.synced = True
        return out

    def staging_blocks(self, req_id: str) -> tuple[int, ...] | None:
        """The request's staging blocks once landed and synced, else None."""
        req = self._live(req_id)
        if req is None or not req.synced or req.lease is None:
            return None
        return req.lease

    def mark_registered(self, req_id: str) -> None:
        req = self._live(req_id)
        if req is not None:
            req.registered = True

    def mark_finished(self, req_id: str) -> bool:
        """Records a scheduler finish that arrived before registration."""
        req = self._live(req_id)
        if req is None or req.registered:
            return False
        req.finished = True
        return True

    def is_finished(self, req_id: str) -> bool:
        req = self._live(req_id)
        return req is not None and req.finished

    def release(self, req_id: str) -> None:
        """Frees the request's leases, each after its exchange if not run yet."""
        for req in [r for (rid, _), r in self._requests.items() if rid == req_id]:
            if req.scheduled and not req.exchanged:
                req.dropped = True
            else:
                self._forget(req)

    def _forget(self, req: _Request) -> None:
        self.leases.release(self._lease_key(req))
        self._requests.pop((req.req_id, req.uuid), None)

    @property
    def requests(self) -> Sequence[str]:
        return tuple(rid for rid, _ in self._requests)


class StagingAccount:
    """Scheduler-side count of staging blocks, released when every unit finished."""

    def __init__(self, num_blocks: int):
        self.num_blocks = int(num_blocks)
        self._held: dict[str, int] = {}

    @property
    def free_blocks(self) -> int:
        return self.num_blocks - sum(self._held.values())

    def admit(self, req_id: str, pages: int) -> bool:
        """Holds ``pages`` for the request, replacing what it held; False if full."""
        previous = self._held.pop(req_id, 0)
        if pages > self.free_blocks:
            if previous:
                self._held[req_id] = previous
            return False
        self._held[req_id] = int(pages)
        return True

    def release(self, req_id: str) -> None:
        self._held.pop(req_id, None)
