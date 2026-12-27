# SPDX-License-Identifier: Apache-2.0
"""Shared-memory side channel for staged-offload unpacks (`staging_side_channel`).

The scheduler (EngineCore process) and every worker of one engine run on one
host. Without this channel a landed load's unpack ships in a step's metadata
and each rank's ack rides a later step's aggregated output, so under pipeline
parallelism a staging row stays held for about one full pipeline traversal
after its data landed. With it:

- the scheduler posts each landed load part as a record `(seq, part_id, gate,
  rows, blocks)` to one shared ring that every worker reads (single
  producer, one read index per worker);
- each worker copies new records out at its next `start_load_kv` (any step,
  with or without a forward) or `get_transfer_results`, enqueues the unpack
  of the records whose `gate` step it has reached on its main thread, records
  an event, and once that event retires stores the record's seq in its own
  `acked_seq` slot;
- the scheduler frees the part's rows (and lets its request finish) only once
  `min(acked_seq)` over all workers covers the part's seq.

`gate` is the scheduler step whose build added the part's load job, i.e. the
step whose schedule allocated its destination blocks. A rank unpacks a record
only while handling a step >= gate, after that step's late-store packs: every
earlier device use of those blocks (forwards of their previous owners, packs
of their old contents, the draft window's slot map for them) belongs to a
step < gate or to the gate step's late-store packs, so it is already enqueued
on the rank, ahead of the unpack in the rank's in-order device queue. A rank
that lags the scheduler by several steps (the last pipeline stage) therefore
still waits for the gate step, but no longer for the step that ships the
unpack nor for the output that acks it.

`early_gate` (`staging_gate_last_use`; equal to `gate` when off) is the
latest step that used any of the destination blocks before `gate`: a step
that scheduled a request holding one of them (its forward reads or writes
it) or packed one of them for a store, plus one. Every device use of the
blocks on a rank then belongs to a step < early_gate, so it is enqueued before
the rank drains the record at the top of a step >= early_gate, often well
before the gate step. The
draft window (`core.draft_window`) maps blocks to side slots per step, so a
rank that holds draft side caches still waits for `gate` when any of the
record's blocks is mapped on it (`TPURaidenOffloadingConnector._record_gate`);
the scheduler posts `early_gate == gate` when a block has a slot at post time.

A record that does not fit (ring full, or more rows than a slot holds) is not
posted; the caller ships it in the step's metadata as before.

Layout of the segment (all little-endian int64 words):
    header[_HDR_WORDS]  magic, version, creator pid, workers, slots, cap,
                        write index (records ever posted)
    read[workers][8]    per worker: records copied out (word 0 used)
    acked[workers][8]   per worker: highest seq whose unpack retired
    slot[slots][5 + 2 * cap]  seq, part_id, gate, n, early_gate, rows[cap],
                              blocks[cap]
Per-worker words sit on their own 64-byte line. A record's payload is
written before the write index moves past it, and copied out before the read
index does, with a full memory fence in between (`_fence`).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import secrets
import threading
from dataclasses import dataclass
from multiprocessing import resource_tracker, shared_memory

import numpy as np

_MAGIC = 0x5253434831  # "RSCH1"
_VERSION = 2
_HDR_WORDS = 8
_LINE_WORDS = 8  # one 64-byte cache line of int64
# header word indices
_H_MAGIC, _H_VERSION, _H_PID, _H_WORKERS, _H_SLOTS, _H_CAP, _H_WRITE = range(7)
_REC_HDR = 5  # seq, part_id, gate, n, early_gate

DEFAULT_SLOTS = 256

_fence_lock = threading.Lock()


def _fence() -> None:
    """Full memory barrier (a lock round trip), as vLLM's shm_broadcast."""
    _fence_lock.acquire()
    _fence_lock.release()


def channel_name(job_name: str, dp_rank: int) -> str:
    """A fresh segment name for this engine: derived from the Raiden job name
    and dp rank, plus the creator's pid and a random suffix so a segment left
    by a crashed run is never reopened. Workers learn it from the step
    metadata (`staging_channel`), not by deriving it themselves."""
    digest = hashlib.sha1(f"{job_name}|{dp_rank}".encode()).hexdigest()[:10]
    return f"vtpu_rsc_{digest}_{os.getpid()}_{secrets.token_hex(3)}"


@dataclass(frozen=True)
class UnpackRecord:
    seq: int
    part_id: int
    gate: int
    rows: list[int]
    blocks: list[int]
    # staging_gate_last_use: the step from which the unpack is safe on a rank
    # without draft side slots for these blocks (`gate` when off).
    early_gate: int | None = None


def _segment_words(num_workers: int, slots: int, cap: int) -> int:
    return _HDR_WORDS + 2 * num_workers * _LINE_WORDS + slots * (_REC_HDR + 2 * cap)


class StagingSideChannel:
    """One engine's unpack ring plus per-worker ack words in shared memory.

    `create` (scheduler) makes a new segment; `open` (worker) attaches to it.
    Only the creator unlinks it (`close(unlink=True)`, or at interpreter exit
    through the resource tracker if the process dies first).
    """

    def __init__(self, shm: shared_memory.SharedMemory, *, owner: bool):
        self._shm = shm
        self.owner = owner
        self.name = shm.name
        buf = np.ndarray((shm.size // 8,), dtype=np.int64, buffer=shm.buf)
        hdr = buf[:_HDR_WORDS]
        if int(hdr[_H_MAGIC]) != _MAGIC or int(hdr[_H_VERSION]) != _VERSION:
            raise RuntimeError(
                f"staging side channel {shm.name}: bad header "
                f"(magic {int(hdr[_H_MAGIC]):#x}, version {int(hdr[_H_VERSION])})"
            )
        self.num_workers = int(hdr[_H_WORKERS])
        self.slots = int(hdr[_H_SLOTS])
        self.cap = int(hdr[_H_CAP])
        self._buf = buf
        self._hdr = hdr
        off = _HDR_WORDS
        n = self.num_workers * _LINE_WORDS
        self._read = buf[off : off + n].reshape(self.num_workers, _LINE_WORDS)
        off += n
        self._acked = buf[off : off + n].reshape(self.num_workers, _LINE_WORDS)
        off += n
        self._ring = buf[off : off + self.slots * (_REC_HDR + 2 * self.cap)].reshape(
            self.slots, _REC_HDR + 2 * self.cap
        )
        # Producer only: next seq (seqs start at 1; acked 0 means none).
        self._next_seq = int(hdr[_H_WRITE]) + 1
        self._closed = False

    # -- lifetime ------------------------------------------------------------

    @classmethod
    def create(
        cls, name: str, num_workers: int, cap: int, slots: int = DEFAULT_SLOTS
    ) -> StagingSideChannel:
        if num_workers <= 0 or cap <= 0 or slots <= 0:
            raise ValueError(
                f"staging side channel needs workers, cap and slots > 0, got "
                f"{num_workers}, {cap}, {slots}"
            )
        size = _segment_words(num_workers, slots, cap) * 8
        shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        buf = np.ndarray((size // 8,), dtype=np.int64, buffer=shm.buf)
        buf[:] = 0
        buf[_H_PID] = os.getpid()
        buf[_H_WORKERS] = num_workers
        buf[_H_SLOTS] = slots
        buf[_H_CAP] = cap
        buf[_H_VERSION] = _VERSION
        _fence()
        buf[_H_MAGIC] = _MAGIC
        del buf
        return cls(shm, owner=True)

    @classmethod
    def open(cls, name: str) -> StagingSideChannel:
        shm = shared_memory.SharedMemory(name=name, create=False)
        creator = int(
            np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=_H_PID * 8)[0]
        )
        if creator != os.getpid():
            # Python < 3.13 registers every attached segment with this
            # process's resource tracker, which would unlink the creator's
            # segment when this worker exits; only the creator owns it.
            with contextlib.suppress(KeyError, ValueError, OSError):
                resource_tracker.unregister(
                    shm._name,  # type: ignore[attr-defined]
                    "shared_memory",
                )
        return cls(shm, owner=False)

    def close(self, unlink: bool | None = None) -> None:
        """Detach; the owner also unlinks (unless `unlink=False`)."""
        if self._closed:
            return
        self._closed = True
        # Drop the numpy views before closing the mapping.
        self._buf = self._hdr = None  # type: ignore[assignment]
        self._read = self._acked = self._ring = None  # type: ignore[assignment]
        # BufferError: a caller still holds a view; the mapping then goes
        # with it.
        with contextlib.suppress(BufferError):
            self._shm.close()
        if self.owner if unlink is None else unlink:
            with contextlib.suppress(FileNotFoundError):
                self._shm.unlink()

    @property
    def closed(self) -> bool:
        return self._closed

    # -- producer (scheduler) -----------------------------------------------

    def free_slots(self) -> int:
        write = int(self._hdr[_H_WRITE])
        oldest = int(self._read[:, 0].min())
        return self.slots - (write - oldest)

    def post(
        self,
        part_id: int,
        gate: int,
        rows: list[int],
        blocks: list[int],
        early_gate: int | None = None,
    ) -> int | None:
        """Posts one record to every worker; its seq, or None if it does not
        fit (the caller falls back to the step metadata). `early_gate`
        (staging_gate_last_use) defaults to `gate`."""
        n = len(rows)
        assert n == len(blocks) and n > 0
        early = gate if early_gate is None else min(int(early_gate), int(gate))
        if n > self.cap or self.free_slots() <= 0:
            return None
        write = int(self._hdr[_H_WRITE])
        seq = self._next_seq
        slot = self._ring[write % self.slots]
        slot[0] = seq
        slot[1] = part_id
        slot[2] = gate
        slot[3] = n
        slot[4] = early
        slot[_REC_HDR : _REC_HDR + n] = rows
        slot[_REC_HDR + self.cap : _REC_HDR + self.cap + n] = blocks
        _fence()
        self._hdr[_H_WRITE] = write + 1
        self._next_seq = seq + 1
        return seq

    def acked(self) -> np.ndarray:
        """Each worker's `acked_seq` (a copy)."""
        return self._acked[:, 0].copy()

    def min_acked(self) -> int:
        return int(self._acked[:, 0].min())

    # -- consumer (worker) --------------------------------------------------

    def consume(self, rank: int) -> list[UnpackRecord]:
        """Copies out every record `rank` has not read yet."""
        read = int(self._read[rank, 0])
        write = int(self._hdr[_H_WRITE])
        if write == read:
            return []
        _fence()
        out: list[UnpackRecord] = []
        cap = self.cap
        for idx in range(read, write):
            slot = self._ring[idx % self.slots]
            n = int(slot[3])
            out.append(
                UnpackRecord(
                    seq=int(slot[0]),
                    part_id=int(slot[1]),
                    gate=int(slot[2]),
                    rows=slot[_REC_HDR : _REC_HDR + n].tolist(),
                    blocks=slot[_REC_HDR + cap : _REC_HDR + cap + n].tolist(),
                    early_gate=int(slot[4]),
                )
            )
        _fence()
        self._read[rank, 0] = write
        return out

    def ack(self, rank: int, seq: int) -> None:
        """`rank`'s unpacks through `seq` retired (monotone)."""
        if seq > int(self._acked[rank, 0]):
            self._acked[rank, 0] = seq
