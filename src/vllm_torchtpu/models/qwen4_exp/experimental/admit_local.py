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
"""Stage-3 load admission on the decode without the symmetric collectives.

``QWEN4_EXP_PD_LOCAL_ADMISSION=1`` (default off) on a consumer with
model-owned staging (``pd_staging.StagedConsumer``); a no-op on a producer:

- **Release rule.** A load's staging pages are released only in a step the
  engine names (``repack_landed``: a repack list or the drop list). A rank
  that reaches a failed terminal at its own time (a native failure, abort
  cleanup, its own uncertain deadline, a "failed" from the outcome broadcast)
  moves the load's uuid into ``to_drop`` instead of releasing it. Every rank
  then holds the same free map, reservations and quarantine, a function of
  the metadata sequence and the named steps.
- **No admission collective (A).** Each rank reserves from its own free map
  (``stage3_admission.prepare`` without a group) and parked deadlines use the
  engine's clock (``build_connector_meta`` stamps ``qwen_engine_time``).
- **No staged check (B).** Followers return before staging a submit task;
  the leader enters the load in ``_stage3_tp_submits`` before it stages, so a
  staging failure reaches the followers through the outcome broadcast (C) in
  the same step's poll. C itself is unchanged.
- **Detector.** After each pass with candidates a rank reports, in its worker
  metadata, the pass number and a digest of its free map, reservations,
  quarantine and parked loads. The engine compares the digests of each pass
  on arrival; a difference, a gap in a rank's pass numbers, or a pass still
  short of every rank's digest when a rank has reported two passes beyond it
  stops the engine (``DigestMismatch``). The free map enters as a running
  digest kept where the map is written (``track_free_map``); every
  ``ANCHOR_EVERY``-th pass reads the whole map instead, and a rank whose
  running value differs from that read reports the drift, which stops the
  engine as well.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Protocol

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata

from vllm_torchtpu import envs as shared_envs  # experimental-env-read: shared

from . import envs

# Every ANCHOR_EVERY-th pass the free map is read whole (the running digest's
# anchor).
ANCHOR_EVERY = 256
# The free-map digest's per-page keys; the same on every rank.
_FREE_KEY_SEED = 0x51A6ED

_PagesByOwner = Mapping[object, Sequence[int]]


class _StagingLike(Protocol):
    free: torch.Tensor
    reservations: Mapping[object, _PagesByOwner]
    _take_pages: Callable[[object, object, object, object], _PagesByOwner | None]
    _mark_free: Callable[[Iterable[int] | np.ndarray], object]
    reserve: Callable[..., bool]
    release: Callable[[object], object]

    def quarantined_pages(self) -> int: ...


class _WorkerLike(Protocol):
    _staging: _StagingLike
    _admit_to_drop: Sequence[object]
    _pending_repacks: Mapping[object, object]
    _stage3_submitted_loads: Mapping[object, object]
    _stage3_destination_waits: Mapping[object, object]
    _stage3_tp_submits: Mapping[object, object]
    tp_rank: int
    _admit_pass: int
    _admit_drops: int


class _ParallelConfigLike(Protocol):
    tensor_parallel_size: int | None


class _VllmConfigLike(Protocol):
    parallel_config: _ParallelConfigLike


def enabled() -> bool:
    return bool(
        shared_envs.QWEN4_EXP_PD_LOCAL_ADMISSION  # experimental-env-read: shared
    )


def refusals(worker: _WorkerLike) -> list[str]:
    """Why the switch cannot run with this configuration (empty: it can).

    Every listed mode releases at a rank's own time, keeps a per-load
    collective, or shares the worker metadata the digests ride on.
    """
    from vllm_torchtpu.distributed import utils as dist_utils

    why = []
    if not bool(envs.QWEN4_EXP_PD_SYNC_REPACK):
        why.append("needs QWEN4_EXP_PD_SYNC_REPACK (release in a named step)")
    if not bool(envs.QWEN4_EXP_PD_BATCHED_ADMISSION):
        why.append("needs QWEN4_EXP_PD_BATCHED_ADMISSION (the pass decides alone)")
    if not bool(envs.QWEN4_EXP_PD_FAST_ADMIT):
        why.append(
            "needs QWEN4_EXP_PD_FAST_ADMIT (the reservation digest is taken there)"
        )
    if dist_utils.get_raiden_inline_load():
        why.append(
            "TPU_RAIDEN_INLINE_LOAD submits synchronously with its own collectives"
        )
    if getattr(worker._staging, "shared", None) is not None:
        why.append("QWEN4_EXP_PD_SHARED_COMPRESSED lands loads with TP collectives")
    if worker.__dict__.get("_pd_send_results") is not None:
        why.append("raiden_pd_send_completion's results ride the same worker metadata")
    return why


def _take_array(pages: _PagesByOwner) -> np.ndarray:
    return np.asarray(
        [p for owner_pages in pages.values() for p in owner_pages], dtype=np.int64
    )


def track_free_map(staging: _StagingLike) -> None:
    """Keeps a running 64-bit digest of ``staging``'s free map and a CRC per
    reservation.

    The digest is the XOR of a fixed per-page key over the free pages,
    updated where the map is written (``_take_pages``, ``_mark_free``), so a
    pass reads no page of the map. Each reservation's pages enter
    ``_take_crcs`` by their CRC, and a released reservation's quarantine entry
    carries it as a third item. The consumer's methods are wrapped on the
    instance; ``start_free_hash`` reads the whole map again (after the map is
    overwritten as a whole).
    """
    st = staging.__dict__
    if st.get("_free_keys") is not None:
        return
    take_crcs: dict[object, int | None] = {}
    st["_take_crcs"] = take_crcs
    take_pages, mark_free = staging._take_pages, staging._mark_free
    reserve, release = staging.reserve, staging.release

    def _take_pages(
        free: object, owners: object, counts: object, reduced_free: object
    ) -> _PagesByOwner | None:
        pages = take_pages(free, owners, counts, reduced_free)
        if pages is not None:
            take = _take_array(pages)
            # The pages come from a map equal to this rank's own (the release
            # rule), so each one turns from free to taken; a page that did not
            # shows at the next anchor.
            if len(take):
                st["_free_hash"] ^= int(np.bitwise_xor.reduce(st["_free_keys"][take]))
            st["_last_take_crc"] = zlib.crc32(np.ascontiguousarray(take).tobytes())
        return pages

    def _mark_free(pages: Iterable[int] | np.ndarray) -> object:
        idx = np.asarray(pages, dtype=np.int64)
        changed = idx[staging.free.numpy()[idx] == 0]
        if len(changed):
            st["_free_hash"] ^= int(np.bitwise_xor.reduce(st["_free_keys"][changed]))
        return mark_free(pages)

    def _reserve(uuid: object, *args: object, **kwargs: object) -> bool:
        new = uuid not in staging.reservations
        st.pop("_last_take_crc", None)
        ok = reserve(uuid, *args, **kwargs)
        if ok and new and uuid in staging.reservations:
            st["_take_crcs"][uuid] = st.pop("_last_take_crc", None)
        return ok

    def _release(uuid: object) -> object:
        crc = st["_take_crcs"].pop(uuid, None)
        quarantine = st.get("quarantine")
        before = len(quarantine) if quarantine is not None else 0
        pages = release(uuid)
        quarantine = st.get("quarantine")
        if crc is not None and quarantine is not None and len(quarantine) > before:
            quarantine[-1].append(crc)
        return pages

    st["_take_pages"], st["_mark_free"] = _take_pages, _mark_free
    st["reserve"], st["release"] = _reserve, _release
    start_free_hash(staging)


def start_free_hash(staging: _StagingLike) -> None:
    """Reads the whole free map into the running digest."""
    st = staging.__dict__
    keys = st.get("_free_keys")
    if keys is None or len(keys) != int(staging.free.numel()):
        keys = np.random.default_rng(_FREE_KEY_SEED).integers(
            0,
            np.iinfo(np.uint64).max,
            size=int(staging.free.numel()),
            dtype=np.uint64,
            endpoint=True,
        )
        st["_free_keys"] = keys
    st["_free_hash"] = full_free_hash(staging)


def full_free_hash(staging: _StagingLike) -> int:
    """The free-map digest read from the whole map (the running digest's
    anchor)."""
    keys = staging.__dict__["_free_keys"]
    return int(np.bitwise_xor.reduce(keys[staging.free.numpy() != 0]))


def state_digest(
    staging: _StagingLike,
    waits: Mapping[object, tuple[object, float, *tuple[object, ...]]],
    free_hash: int | None = None,
) -> int:
    """CRC32 of the admission state a rank holds after a pass.

    The free map (``free_hash``, else its running digest, else its bytes),
    the reservations (uuid order; each reservation's pages by the CRC taken
    when it was reserved, and its owner counts), the quarantine (steps left
    and the released reservation's CRC) and the parked loads (request id and
    deadline, in order).
    """
    if free_hash is None:
        free_hash = staging.__dict__.get("_free_hash")
    if free_hash is None:
        crc = zlib.crc32(staging.free.numpy().tobytes())
    else:
        crc = zlib.crc32(int(free_hash).to_bytes(8, "little"))
    takes = staging.__dict__.get("_take_crcs", {})
    reservations = sorted(
        (uuid, takes.get(uuid), tuple(len(p) for p in pages.values()))
        for uuid, pages in staging.reservations.items()
    )
    quarantine = [
        (entry[0], len(entry[1]), entry[2] if len(entry) > 2 else None)
        for entry in staging.__dict__.get("quarantine", ())
    ]
    parked = [(d, float(entry[1])) for d, entry in waits.items()]
    return zlib.crc32(repr((reservations, quarantine, parked)).encode(), crc)


class AdmitDigests(KVConnectorWorkerMetadata):
    """Worker metadata: per-pass admission digests and anchor drifts.

    ``digests`` is ``{pass: {rank: digest}}`` and ``drift`` ``{pass: {rank:
    (running, read)}}`` (an anchor pass whose running free-map digest
    differed from the map read whole). Truthy when it holds either, so a
    step without a forward still carries it.
    """

    def __init__(
        self,
        digests: dict[int, dict[int, int]] | None = None,
        drift: dict[int, dict[int, tuple[int, int]]] | None = None,
    ) -> None:
        self.digests = digests or {}
        self.drift = drift or {}

    def __bool__(self) -> bool:
        return bool(self.digests or self.drift)

    def aggregate(self, other: object) -> AdmitDigests:
        merged = {p: dict(r) for p, r in self.digests.items()}
        for p, ranks in getattr(other, "digests", {}).items():
            slot = merged.setdefault(p, {})
            for rank, digest in ranks.items():
                if rank in slot and slot[rank] != digest:
                    raise DigestMismatch(f"pass {p}: rank {rank} reported two digests")
                slot[rank] = digest
        drift = {p: dict(r) for p, r in self.drift.items()}
        for p, ranks in getattr(other, "drift", {}).items():
            drift.setdefault(p, {}).update(ranks)
        return AdmitDigests(merged, drift)


class DigestMismatch(RuntimeError):
    """The decode ranks' admission states differ (or a rank's reports stopped)."""


class DigestChecker:
    """Engine side: compares each pass's digests as they arrive."""

    def __init__(self, world: int) -> None:
        self.world = int(world)
        self.pending: dict[int, dict[int, int]] = {}
        self.last: dict[int, int] = {}
        self.complete = 0

    def add(
        self,
        digests: dict[int, dict[int, int]],
        drift: dict[int, dict[int, tuple[int, int]]] | None = None,
    ) -> None:
        drift = drift or {}
        for p in sorted(drift):
            rank, (running, read) = min(drift[p].items())
            raise DigestMismatch(
                f"pass {p}: rank {rank}'s running free-map digest {running:#018x} "
                f"differs from its map read whole {read:#018x}"
            )
        for p in sorted(digests):
            for rank, digest in sorted(digests[p].items()):
                last = self.last.get(rank, 0)
                if p != last + 1:
                    raise DigestMismatch(
                        f"rank {rank} reported pass {p} after pass {last} "
                        "(a gap or a repeat)"
                    )
                self.last[rank] = p
                slot = self.pending.setdefault(p, {})
                differ = sorted(r for r, d in slot.items() if d != digest)
                if differ:
                    raise DigestMismatch(
                        f"pass {p}: rank {rank} digest {digest:#010x} differs from "
                        f"ranks {differ} ({slot[differ[0]]:#010x})"
                    )
                slot[rank] = digest
                if len(slot) == self.world:
                    del self.pending[p]
                    self.complete += 1
        ahead = max(self.last.values(), default=0)
        for p, slot in self.pending.items():
            if ahead >= p + 2:
                missing = sorted(set(range(self.world)) - set(slot))
                raise DigestMismatch(
                    f"pass {p} still lacks ranks {missing} while a rank reported "
                    f"pass {ahead}"
                )


def world_size(vllm_config: _VllmConfigLike) -> int:
    parallel = vllm_config.parallel_config
    return int(parallel.tensor_parallel_size or 1)


def drained(worker: _WorkerLike) -> bool:
    """Whether no load holds admission state on this rank."""
    staging = worker._staging
    return not (
        staging.reservations
        or worker._admit_to_drop
        or worker._pending_repacks
        or worker._stage3_submitted_loads
        or worker._stage3_destination_waits
        or worker._stage3_tp_submits
    )


def state_line(worker: _WorkerLike, why: str) -> str:
    staging = worker._staging
    return (
        f"q38 ADMIT-LOCAL state rank={int(worker.tp_rank)} why={why} "
        f"passes={worker._admit_pass} pages={int(staging.free.numel())} "
        f"free={int(staging.free.sum())} quarantined={staging.quarantined_pages()} "
        f"reserved_loads={len(staging.reservations)} "
        f"to_drop={len(worker._admit_to_drop)} "
        f"pending_repacks={len(worker._pending_repacks)} "
        f"submitted={len(worker._stage3_submitted_loads)} "
        f"parked={len(worker._stage3_destination_waits)} "
        f"tp_submits={len(worker._stage3_tp_submits)} "
        f"drops={worker._admit_drops}"
    )
