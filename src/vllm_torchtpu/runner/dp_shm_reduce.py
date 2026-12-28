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
"""Lock-free POSIX ``/dev/shm`` MAX all-reduce for single-host DP lockstep.

Under single-host DP/EP lockstep, every decode step synchronizes a small vector
of int64 step metadata across local DP ranks (``TPUModelRunner._dp_coordinated_step``).
Running Gloo over loopback TCP on every decode step adds socket and kernel
scheduling jitter. When opted in via ``VLLM_TPU_DP_SHM_REDUCE=1`` and all ranks
of the DP group share ``/dev/shm`` on one Linux x86_64 host, this module
replaces that per-step all-reduce with a double-buffered, cache-line-aligned
spin-reduce in shared memory.

Memory layout (int64 elements, 128-byte aligned slots to avoid false sharing):
  - Header slot (128 B): slot 0 stores a random 63-bit handshake nonce used at
    initialization to verify every rank mapped the same physical pages.
  - Two step buffers (``buf = seq & 1``), each with ``world_size`` slots of
    128 B (16 int64s): ``slot[0]`` is the monotonic step sequence number
    (``seq >= 1``) published last; ``slot[1..n]`` hold the int64 payload.

Double-buffering is race-free because rank ``r`` only enters step ``seq`` after
observing every peer publish ``seq - 1`` in buffer ``(seq - 1) & 1``, which
proves every peer finished reading buffer ``seq & 1`` from step ``seq - 2``.
On x86_64 (TSO), 8-byte aligned int64 stores and loads are single-copy atomic
and preserve store-store / load-load ordering, so writing ``slot[1..n]`` before
``slot[0] = seq`` and polling ``slot[0] == seq`` before reading ``slot[1..n]``
provides release/acquire synchronization without locks.

Rank 0 unlinks the ``/dev/shm`` file immediately after the initialization
barrier once every rank holds its ``mmap``, so no stale files remain in
``/dev/shm`` if a worker crashes or is killed with SIGKILL after initialization.
"""

from __future__ import annotations

import contextlib
import mmap
import os
import platform
import secrets
import sys
import tempfile
import time
from collections.abc import Sequence
from typing import Any

import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_SHM_DIR = "/dev/shm"
_INT64_BYTES = 8
# 128 bytes (2 x86_64 cache lines) per rank slot avoids false sharing.
_SLOT_BYTES = 128
_SLOT_INT64S = _SLOT_BYTES // _INT64_BYTES
MAX_VALUES = _SLOT_INT64S - 1
_NUM_BUFFERS = 2
_HEADER_INT64S = _SLOT_INT64S

# Spin tightly while peers arrive within normal decode jitter, then back off to
# short sleeps so idle ranks do not burn CPU during long prefills or compiles.
_DEFAULT_SPIN_CHECK_INTERVAL = 64
_DEFAULT_SPIN_TIMEOUT_S = 0.001
_DEFAULT_BACKOFF_SLEEP_S = 0.0001


def _is_supported_host() -> bool:
    return sys.platform == "linux" and platform.machine() == "x86_64"


class DPShmMaxReducer:
    """Lock-free ``/dev/shm`` int64 MAX all-reduce across local DP ranks."""

    _mm: mmap.mmap | None = None
    _raw_view: memoryview | None = None
    _view: memoryview | None = None

    def __init__(
        self,
        mm: mmap.mmap,
        rank: int,
        world_size: int,
        *,
        spin_timeout_s: float = _DEFAULT_SPIN_TIMEOUT_S,
        backoff_sleep_s: float = _DEFAULT_BACKOFF_SLEEP_S,
        spin_check_interval: int = _DEFAULT_SPIN_CHECK_INTERVAL,
        timeout_s: float | None = None,
    ) -> None:
        if world_size < 2:
            raise ValueError(f"world_size must be >= 2, got {world_size}")
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")
        if timeout_s is not None and timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")
        self._mm = mm
        self._raw_view = memoryview(mm)
        self._view = self._raw_view.cast("q")
        self._rank = rank
        self._world_size = world_size
        self._seq = 0
        self._failed = False
        self._spin_timeout_s = spin_timeout_s
        self._backoff_sleep_s = backoff_sleep_s
        self._spin_check_interval = max(1, spin_check_interval)
        self._timeout_s = timeout_s

        buf_stride = world_size * _SLOT_INT64S
        self._my_offsets = (
            _HEADER_INT64S + rank * _SLOT_INT64S,
            _HEADER_INT64S + buf_stride + rank * _SLOT_INT64S,
        )
        self._peer_offsets = (
            tuple(
                _HEADER_INT64S + r * _SLOT_INT64S
                for r in range(world_size)
                if r != rank
            ),
            tuple(
                _HEADER_INT64S + buf_stride + r * _SLOT_INT64S
                for r in range(world_size)
                if r != rank
            ),
        )

    @classmethod
    def try_create(
        cls,
        dp_group: Any,
        *,
        shm_dir: str = _SHM_DIR,
        spin_timeout_s: float = _DEFAULT_SPIN_TIMEOUT_S,
        backoff_sleep_s: float = _DEFAULT_BACKOFF_SLEEP_S,
        timeout_s: float | None = None,
    ) -> DPShmMaxReducer | None:
        """Create a shared-memory reducer if enabled and all ranks share ``shm_dir``.

        Returns ``None`` (falling back to Gloo ``all_reduce``) when
        ``VLLM_TPU_DP_SHM_REDUCE`` is off (the default), when
        ``world_size <= 1`` or ``cpu_group is None``, on non-Linux-x86_64
        hosts, or when any rank cannot open and verify rank 0's ``/dev/shm``
        mapping (for example, multi-host DP).

        When ``timeout_s`` is omitted, uses ``dp_group.cpu_timeout`` (falling
        back to ``default_pg_timeout``), matching the Gloo CPU group timeout.
        """
        cpu_group = dp_group.cpu_group
        world_size = int(dp_group.world_size)
        rank = int(dp_group.rank_in_group)
        if cpu_group is None or world_size <= 1:
            return None
        if not envs.VLLM_TPU_DP_SHM_REDUCE:
            return None
        if not _is_supported_host():
            logger.info_once(
                "DP /dev/shm spin-reduce requires Linux x86_64 (got %s/%s); "
                "using Gloo all_reduce.",
                sys.platform,
                platform.machine(),
            )
            return None

        if timeout_s is None:
            timeout = (
                dp_group.cpu_timeout
                if dp_group.cpu_timeout is not None
                else default_pg_timeout
            )
            timeout_s = timeout.total_seconds()
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")

        total_bytes = (_HEADER_INT64S + _NUM_BUFFERS * world_size * _SLOT_INT64S) * (
            _INT64_BYTES
        )

        created_path: str | None = None
        init_payload: tuple[str, int, int, int] | None = None
        rank0_error: str | None = None
        mm: mmap.mmap | None = None
        keep_mm = False

        try:
            if rank == 0:
                try:
                    nonce = secrets.randbits(63) or 1
                    with tempfile.NamedTemporaryFile(
                        prefix="vllm_tpu_dp_sync_",
                        dir=shm_dir,
                        delete=False,
                    ) as shm_file:
                        created_path = shm_file.name
                        # Pre-allocate backing pages up front so later writes
                        # cannot raise SIGBUS if /dev/shm fills up.
                        os.posix_fallocate(shm_file.fileno(), 0, total_bytes)
                        shm_file.seek(0)
                        shm_file.write(nonce.to_bytes(_INT64_BYTES, sys.byteorder))
                        shm_file.flush()
                        st = os.fstat(shm_file.fileno())
                    init_payload = (created_path, st.st_dev, st.st_ino, nonce)
                except OSError as exc:
                    rank0_error = f"{type(exc).__name__}: {exc}"

            gathered_init: list[Any] = [None] * world_size
            dist.all_gather_object(
                gathered_init,
                (init_payload, rank0_error) if rank == 0 else None,
                group=cpu_group,
            )
            rank0_payload, rank0_err = gathered_init[0]
            if rank0_err is not None or rank0_payload is None:
                logger.warning_once(
                    "DP /dev/shm sync initialization failed on rank 0 (%s); "
                    "falling back to Gloo all_reduce.",
                    rank0_err,
                )
                return None

            path, expected_dev, expected_ino, expected_nonce = rank0_payload
            open_error: str | None = None
            try:
                # Open without O_CREAT so a remote host in multi-host DP fails
                # instead of mapping a private zero-filled file.
                fd = os.open(path, os.O_RDWR)
                try:
                    st = os.fstat(fd)
                    if (
                        st.st_dev != expected_dev
                        or st.st_ino != expected_ino
                        or st.st_size != total_bytes
                    ):
                        raise OSError(
                            "shared-memory file identity mismatch "
                            f"(got dev={st.st_dev}, ino={st.st_ino}, size={st.st_size})"
                        )
                    mm = mmap.mmap(
                        fd,
                        total_bytes,
                        flags=mmap.MAP_SHARED,
                        prot=mmap.PROT_READ | mmap.PROT_WRITE,
                    )
                finally:
                    os.close(fd)
                observed_nonce = int.from_bytes(mm[:_INT64_BYTES], sys.byteorder)
                if observed_nonce != expected_nonce:
                    raise OSError("shared-memory handshake nonce mismatch")
            except OSError as exc:
                open_error = f"{type(exc).__name__}: {exc}"
                if mm is not None:
                    mm.close()
                    mm = None

            open_errors: list[str | None] = [None] * world_size
            dist.all_gather_object(open_errors, open_error, group=cpu_group)

            failures = [
                f"rank {r}: {err}"
                for r, err in enumerate(open_errors)
                if err is not None
            ]
            if failures:
                logger.info_once(
                    "DP /dev/shm sync unavailable across all ranks (%s); "
                    "falling back to Gloo all_reduce.",
                    "; ".join(failures),
                )
                return None

            keep_mm = True
        finally:
            # Unlink once every rank has had its chance to mmap (or on error);
            # live mappings stay valid until closed or process exit.
            if created_path is not None:
                _unlink_quietly(created_path)
            if not keep_mm and mm is not None:
                mm.close()

        assert mm is not None
        logger.info_once(
            "Enabled lock-free /dev/shm spin-reduce for DP step sync (world_size=%d).",
            world_size,
        )
        return cls(
            mm,
            rank=rank,
            world_size=world_size,
            spin_timeout_s=spin_timeout_s,
            backoff_sleep_s=backoff_sleep_s,
            timeout_s=timeout_s,
        )

    def all_reduce_max(self, values: Sequence[int]) -> list[int]:
        """Compute element-wise int64 MAX across all ranks in the DP group.

        Raises ``TimeoutError`` if a peer does not publish within ``timeout_s``.
        Once a call times out, the sequence number is already published and the
        reducer is out of step with its peers, so subsequent calls raise
        ``RuntimeError``.
        """
        view = self._view
        if view is None:
            raise RuntimeError("DPShmMaxReducer is closed")
        if self._failed:
            raise RuntimeError(
                "DPShmMaxReducer cannot be reused after a previous timeout"
            )
        n = len(values)
        if n > MAX_VALUES:
            raise ValueError(
                f"DPShmMaxReducer supports at most {MAX_VALUES} int64 values, got {n}"
            )

        out = [int(v) for v in values]
        seq = self._seq + 1
        buf_idx = seq & 1
        my_base = self._my_offsets[buf_idx]

        for i, v in enumerate(out):
            view[my_base + 1 + i] = v
        # Publish sequence number after payload (x86_64 TSO store-release).
        view[my_base] = seq
        self._seq = seq

        spin_deadline: float | None = None
        timeout_deadline: float | None = None
        check_interval = self._spin_check_interval

        for peer_base in self._peer_offsets[buf_idx]:
            if view[peer_base] != seq:
                spins = 0
                while view[peer_base] != seq:
                    spins += 1
                    if spins >= check_interval:
                        now = time.monotonic()
                        if spin_deadline is None:
                            spin_deadline = now + self._spin_timeout_s
                            if self._timeout_s is not None:
                                timeout_deadline = now + self._timeout_s
                        if timeout_deadline is not None and now >= timeout_deadline:
                            self._failed = True
                            raise TimeoutError(
                                "Not every DP rank synced within "
                                f"{self._timeout_s:.3g} s (the CPU group "
                                f"timeout) for step seq={seq} on rank "
                                f"{self._rank}/{self._world_size}: a peer "
                                "failed or stalled. Look for its error in the "
                                "logs of every host; if a rank is only slow, "
                                "raise --cpu-distributed-timeout-seconds."
                            )
                        if now >= spin_deadline:
                            time.sleep(self._backoff_sleep_s)
                        spins = 0
            for i in range(n):
                val = view[peer_base + 1 + i]
                if val > out[i]:
                    out[i] = val
        return out

    def close(self) -> None:
        """Release shared-memory views and close the underlying ``mmap``."""
        if self._view is not None:
            self._view.release()
            self._view = None
        if self._raw_view is not None:
            self._raw_view.release()
            self._raw_view = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None

    def __del__(self) -> None:
        self.close()


def _unlink_quietly(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
