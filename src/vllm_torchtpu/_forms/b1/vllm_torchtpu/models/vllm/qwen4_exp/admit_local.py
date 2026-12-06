# SPDX-License-Identifier: Apache-2.0
"""Stage-3 load admission on the decode without the symmetric collectives
(q38 r3 ADMIT-LOCAL, design ``lead/design-admit-2.md``).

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
  digest kept where the map is written; every ``ANCHOR_EVERY``-th pass reads
  the whole map instead, and a rank whose running value differs from that
  read reports the drift, which stops the engine as well.
"""

from __future__ import annotations

import zlib

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorWorkerMetadata

from vllm_torchtpu import envs


# Every ANCHOR_EVERY-th pass the free map is read whole (the running digest's
# anchor).
ANCHOR_EVERY = 256


def enabled() -> bool:
    return bool(envs.QWEN4_EXP_PD_LOCAL_ADMISSION)


def refusals() -> list[str]:
    """Why the switch cannot run with this configuration (empty: it can).
    Every listed mode releases at a rank's own time or keeps a per-load
    collective."""
    from vllm_torchtpu.distributed import utils as dist_utils

    why = []
    if not bool(envs.QWEN4_EXP_PD_SYNC_REPACK):
        why.append("needs QWEN4_EXP_PD_SYNC_REPACK (release in a named step)")
    if int(envs.QWEN4_EXP_PD_SYNC_REPACK_AB_S) > 0:
        why.append(
            "QWEN4_EXP_PD_SYNC_REPACK_AB_S > 0 repacks on landing in its off periods"
        )
    if not bool(envs.QWEN4_EXP_PD_BATCHED_ADMISSION):
        why.append("needs QWEN4_EXP_PD_BATCHED_ADMISSION (the pass decides alone)")
    if int(envs.QWEN4_EXP_PD_BATCHED_ADMISSION_AB_PASSES) > 0:
        why.append(
            "QWEN4_EXP_PD_BATCHED_ADMISSION_AB_PASSES > 0 falls back to per-load "
            "collectives"
        )
    if int(envs.QWEN4_EXP_PD_BATCHED_ADMISSION_CHECK) > 0:
        why.append("QWEN4_EXP_PD_BATCHED_ADMISSION_CHECK runs per-load collectives")
    if not bool(envs.QWEN4_EXP_PD_FAST_ADMIT):
        why.append(
            "needs QWEN4_EXP_PD_FAST_ADMIT (the reservation digest is taken there)"
        )
    if dist_utils.get_raiden_inline_load():
        why.append(
            "TPU_RAIDEN_INLINE_LOAD submits synchronously with its own collectives"
        )
    if bool(envs.QWEN4_EXP_PD_SHARED_COMPRESSED):
        why.append("QWEN4_EXP_PD_SHARED_COMPRESSED lands loads with TP collectives")
    return why


def state_digest(staging, waits: dict, free_hash: int | None = None) -> int:
    """CRC32 of the admission state a rank holds after a pass: the free map
    (``free_hash``, else its running digest, ``StagedConsumer.start_free_hash``,
    else its bytes), the reservations (uuid order; each reservation's pages in
    owner order, by the CRC taken when it was reserved, and its owner counts),
    the quarantine (steps left and the released reservation's CRC) and the
    parked loads (request id and deadline, in order)."""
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
    """Worker metadata: ``digests`` ``{pass: {rank: digest}}`` and ``drift``
    ``{pass: {rank: (running, read)}}`` (an anchor pass whose running free-map
    digest differed from the map read whole). Truthy when it holds either, so a
    step without a forward still carries it."""

    def __init__(
        self,
        digests: dict[int, dict[int, int]] | None = None,
        drift: dict[int, dict[int, tuple[int, int]]] | None = None,
    ) -> None:
        self.digests = digests or {}
        self.drift = drift or {}

    def __bool__(self) -> bool:
        return bool(self.digests or self.drift)

    def aggregate(self, other) -> AdmitDigests:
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
        for p in sorted(drift or ()):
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
                        "ranks "
                        f"{differ} ({slot[differ[0]]:#010x})"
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


def world_size(vllm_config) -> int:
    parallel = vllm_config.parallel_config
    return int(parallel.tensor_parallel_size or 1)


def plants() -> dict[str, tuple[int, ...]]:
    """QWEN4_EXP_PD_LOCAL_ADMISSION_PLANT parsed: name -> integers. Items are
    separated by "," or "+" (the recipes' EXTRA_SERVER_ENV splits on ",")."""
    out = {}
    for item in (
        str(envs.QWEN4_EXP_PD_LOCAL_ADMISSION_PLANT).replace("+", ",").split(",")
    ):
        name, _, value = item.partition("=")
        if name.strip():
            out[name.strip()] = tuple(int(v) for v in value.split(":") if v.strip())
    return out


def drained(worker) -> bool:
    """No load holds admission state on this rank."""
    staging = worker._staging
    return not (
        staging.reservations
        or worker._admit_to_drop
        or worker._pending_repacks
        or worker._stage3_submitted_loads
        or worker._stage3_destination_waits
        or worker._stage3_tp_submits
    )


def state_line(worker, why: str) -> str:
    staging = worker._staging
    c = worker._admit_counts
    return (
        f"q38 ADMIT-LOCAL state rank={int(worker.tp_rank)} why={why} "
        f"passes={worker._admit_pass} pages={int(staging.free.numel())} "
        f"free={int(staging.free.sum())} quarantined={staging.quarantined_pages()} "
        f"reserved_loads={len(staging.reservations)} "
        f"to_drop={len(worker._admit_to_drop)} "
        f"pending_repacks={len(worker._pending_repacks)} "
        f"submitted={len(worker._stage3_submitted_loads)} "
        f"parked={len(worker._stage3_destination_waits)} "
        f"tp_submits={len(worker._stage3_tp_submits)} drops={c['drops']} "
        f"plant_native_fail={c['native_fail']} plant_stage_fail={c['stage_fail']} "
        f"plant_uncertain={c['uncertain']} plant_uncertain_ignored={c['ignored']}"
    )
