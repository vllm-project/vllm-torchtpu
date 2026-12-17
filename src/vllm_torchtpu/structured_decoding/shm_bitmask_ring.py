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
"""Zero-copy /dev/shm ring buffer for structured-output grammar bitmasks.

Eliminates the 9x full-bitmask copy per decode step inside vLLM's
``shm_broadcast`` (1 writer copy in ``EngineCore`` + 8 reader ``bytearray``
copies across TP workers) without patching ``shm_broadcast.py``.

``EngineCore`` fills xgrammar bitmasks directly into a 64-byte-aligned slot
backed by POSIX ``SharedMemory`` and returns a ``ShmBitmaskView(np.ndarray)``
whose ``__reduce_ex__`` pickles a ~120 B handle instead of the raw array.
Workers map the shared segment once, unwrap the view into a plain
``np.ndarray`` before entering ``TPUModelRunner.sample_tokens()``, and write
their per-engine ``local_rank`` completion generation in a ``finally:`` block.

Keep this module free of top-level ``jax``, ``torch_tpu``, ``torch``, and
``vllm`` imports so ``patch_registry.apply("engine_core")`` preserves the
zero-JAX ``EngineCore`` invariant.
"""

from __future__ import annotations

import atexit
import contextlib
import gc
import logging
import math
import multiprocessing.resource_tracker as _resource_tracker
import os
import threading
import time
import weakref
from dataclasses import dataclass
from functools import wraps
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm_torchtpu import envs

if TYPE_CHECKING:
    import torch

_logger = logging.getLogger("vllm." + __name__)

_DEFAULT_MIN_SLOTS = 6
_SHM_MIN_HEADROOM_BYTES = 64 * 1024 * 1024  # 64 MiB safety margin
_ALIGNMENT_BYTES = 64
_DEFAULT_SPIN_TIMEOUT_S = 0.001  # 1 ms non-blocking spin before heap fallback

_TRACKER_LOCK = threading.Lock()
_READER_CACHE_LOCK = threading.Lock()
_READER_SHM_CACHE: dict[str, _ReaderRingMapping] = {}
_PROCESS_READER_IDX: int | None = None

_LIVE_RINGS_LOCK = threading.Lock()
_LIVE_RINGS: weakref.WeakSet[GrammarBitmaskShmRing] = weakref.WeakSet()


def _is_shm_bitmask_enabled() -> bool:
    return bool(envs.VLLM_TPU_SD_SHM_BITMASK)


def _derived_slot_count(vllm_config: Any) -> int:
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    async_sched = bool(getattr(sched_cfg, "async_scheduling", False))
    batch_queue_size = 2 if async_sched else 1
    return max(_DEFAULT_MIN_SLOTS, batch_queue_size + 4)


def _align_up(value: int, alignment: int = _ALIGNMENT_BYTES) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _compute_ring_layout(
    n_slots: int, n_readers: int, max_rows: int, num_words: int
) -> tuple[int, int, int]:
    """Return ``(data_offset, slot_stride_bytes, total_bytes)``."""
    header_bytes = n_slots * n_readers * 8  # uint64[n_slots, n_readers]
    data_offset = _align_up(header_bytes)
    raw_slot_bytes = max_rows * num_words * 4  # int32[max_rows, num_words]
    slot_stride_bytes = _align_up(raw_slot_bytes)
    total_bytes = data_offset + n_slots * slot_stride_bytes
    return data_offset, slot_stride_bytes, total_bytes


def _check_shm_free_space(
    required_bytes: int,
    *,
    shm_path: str = "/dev/shm",
    min_headroom_bytes: int = _SHM_MIN_HEADROOM_BYTES,
) -> tuple[bool, int]:
    """Verify ``/dev/shm`` has at least ``2 * required_bytes + headroom`` free."""
    needed = 2 * required_bytes + min_headroom_bytes
    try:
        st = os.statvfs(shm_path)
        free_bytes = int(st.f_bavail) * int(st.f_frsize)
    except OSError as exc:
        _logger.warning(
            "statvfs(%s) failed (%s); disabling shm bitmask ring", shm_path, exc
        )
        return False, 0
    return free_bytes >= needed, free_bytes


def _is_local_multiproc_eligible(vllm_config: Any) -> tuple[bool, int]:
    """Return ``(eligible, n_readers)`` for single-host ``MultiprocExecutor``.

    Explicitly excludes ``UniProcExecutor`` (no IPC), Ray/multi-host executors,
    and multi-node DP replicas (``nnodes_within_dp > 1``).
    """
    pc = getattr(vllm_config, "parallel_config", None)
    if pc is None:
        return False, 0

    backend = getattr(pc, "distributed_executor_backend", None)
    is_mp = backend == "mp"
    if not is_mp and isinstance(backend, type):
        # Prefer authoritative issubclass check when vllm is importable;
        # fall back to MRO name check for lightweight CPU unit tests.
        try:
            from vllm.v1.executor.multiproc_executor import MultiprocExecutor

            is_mp = issubclass(backend, MultiprocExecutor)
        except ImportError:
            is_mp = any(cls.__name__ == "MultiprocExecutor" for cls in backend.__mro__)
    if not is_mp:
        return False, 0

    world_size = getattr(pc, "world_size", None)
    local_world_size = getattr(pc, "local_world_size", None)
    nnodes_within_dp = getattr(pc, "nnodes_within_dp", None)
    if (
        not isinstance(world_size, int)
        or not isinstance(local_world_size, int)
        or not isinstance(nnodes_within_dp, int)
    ):
        return False, 0
    if local_world_size < 1 or local_world_size != world_size or nnodes_within_dp != 1:
        return False, 0
    return True, local_world_size


def _extract_max_spec_tokens(vllm_config: Any) -> int:
    num_spec = getattr(vllm_config, "num_speculative_tokens", None)
    if num_spec is not None:
        return int(num_spec)
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if (
        spec_cfg is not None
        and getattr(spec_cfg, "num_speculative_tokens", None) is not None
    ):
        return int(spec_cfg.num_speculative_tokens)
    return 0


def _open_existing_shm_untracked(shm_name: str) -> shared_memory.SharedMemory:
    """Attach to an existing SharedMemory segment without registering it in
    this worker's resource_tracker (which would unlink the creator's segment)."""
    with _TRACKER_LOCK:
        orig_register = _resource_tracker.register
        _resource_tracker.register = lambda *args, **kwargs: None  # type: ignore[assignment]
        try:
            return shared_memory.SharedMemory(name=shm_name, create=False)
        finally:
            _resource_tracker.register = orig_register  # type: ignore[assignment]


def _close_shm_quietly(shm: shared_memory.SharedMemory) -> None:
    try:
        shm.close()
    except BufferError:
        gc.collect()
        try:
            shm.close()
        except (BufferError, OSError) as exc:
            _logger.debug("Deferred SharedMemory.close(%s) failed: %s", shm.name, exc)
    except OSError as exc:
        _logger.debug("SharedMemory.close(%s) failed: %s", shm.name, exc)


def _unlink_shm_quietly(shm: shared_memory.SharedMemory) -> None:
    with contextlib.suppress(FileNotFoundError):
        try:
            shm.unlink()
        except OSError as exc:
            _logger.debug("SharedMemory.unlink(%s) failed: %s", shm.name, exc)


class _ReaderRingMapping:
    """Worker-side persistent mapping for one ``EngineCore`` bitmask ring."""

    __slots__ = (
        "shm_name",
        "n_slots",
        "n_readers",
        "max_rows",
        "num_words",
        "shm",
        "reader_done",
        "slot_nps",
    )

    def __init__(
        self,
        shm_name: str,
        n_slots: int,
        n_readers: int,
        max_rows: int,
        num_words: int,
    ) -> None:
        data_offset, slot_stride_bytes, total_bytes = _compute_ring_layout(
            n_slots, n_readers, max_rows, num_words
        )
        shm = _open_existing_shm_untracked(shm_name)
        buf = shm.buf
        if buf is None or shm.size < total_bytes:
            shm.close()
            raise RuntimeError(
                f"SharedMemory {shm_name!r} too small: {shm.size} < {total_bytes}"
            )
        self.shm_name = shm_name
        self.n_slots = n_slots
        self.n_readers = n_readers
        self.max_rows = max_rows
        self.num_words = num_words
        self.shm: shared_memory.SharedMemory | None = shm
        self.reader_done: np.ndarray | None = np.ndarray(
            (n_slots, n_readers), dtype=np.uint64, buffer=buf, offset=0
        )
        self.slot_nps: list[np.ndarray] = [
            np.ndarray(
                (max_rows, num_words),
                dtype=np.int32,
                buffer=buf,
                offset=data_offset + slot_idx * slot_stride_bytes,
            )
            for slot_idx in range(n_slots)
        ]

    def close(self) -> None:
        shm = self.shm
        if shm is None:
            return
        self.shm = None
        self.reader_done = None
        self.slot_nps.clear()
        _close_shm_quietly(shm)


def _get_reader_mapping(
    shm_name: str, n_slots: int, n_readers: int, max_rows: int, num_words: int
) -> _ReaderRingMapping:
    mapping = _READER_SHM_CACHE.get(shm_name)
    if mapping is not None and mapping.shm is not None:
        return mapping
    with _READER_CACHE_LOCK:
        mapping = _READER_SHM_CACHE.get(shm_name)
        if mapping is None or mapping.shm is None:
            mapping = _ReaderRingMapping(
                shm_name, n_slots, n_readers, max_rows, num_words
            )
            _READER_SHM_CACHE[shm_name] = mapping
        return mapping


def close_reader_shm_cache() -> None:
    """Close all worker-side mappings (never unlinks creator segments)."""
    with _READER_CACHE_LOCK:
        mappings = list(_READER_SHM_CACHE.values())
        _READER_SHM_CACHE.clear()
    for mapping in mappings:
        mapping.close()


atexit.register(close_reader_shm_cache)


@dataclass
class ShmBitmaskHandle:
    """Completion ack handle for one received ``ShmBitmaskView``."""

    shm_name: str
    slot_idx: int
    gen: int
    reader_done: np.ndarray
    n_readers: int
    released: bool = False
    _finalizer: weakref.finalize | None = None

    def disarm_finalizer(self) -> None:
        fin = self._finalizer
        if fin is not None:
            fin.detach()
            self._finalizer = None


def register_shm_reader_idx(local_rank: int) -> None:
    """Record this worker process's per-EngineCore ``local_rank``."""
    global _PROCESS_READER_IDX
    _PROCESS_READER_IDX = int(local_rank)


def release_shm_bitmask(handle: ShmBitmaskHandle | None, reader_idx: int) -> None:
    """Acknowledge that worker ``reader_idx`` has finished reading the slot."""
    if handle is None or handle.released:
        return
    handle.released = True
    handle.disarm_finalizer()
    idx = int(reader_idx)
    if idx < 0 or idx >= handle.n_readers:
        _logger.error(
            "ShmBitmaskHandle reader_idx=%d out of range [0, %d) for %s slot=%d",
            idx,
            handle.n_readers,
            handle.shm_name,
            handle.slot_idx,
        )
        return
    handle.reader_done[handle.slot_idx, idx] = np.uint64(handle.gen)


def _finalizer_release(handle: ShmBitmaskHandle) -> None:
    if not handle.released and _PROCESS_READER_IDX is not None:
        release_shm_bitmask(handle, _PROCESS_READER_IDX)


def _reconstruct_shm_bitmask(
    shm_name: str,
    slot_idx: int,
    num_rows: int,
    num_words: int,
    max_rows: int,
    n_slots: int,
    n_readers: int,
    gen: int,
) -> ShmBitmaskView:
    mapping = _get_reader_mapping(shm_name, n_slots, n_readers, max_rows, num_words)
    assert mapping.reader_done is not None
    arr = mapping.slot_nps[slot_idx][:num_rows, :num_words]
    handle = ShmBitmaskHandle(
        shm_name=shm_name,
        slot_idx=slot_idx,
        gen=gen,
        reader_done=mapping.reader_done,
        n_readers=n_readers,
    )
    view = ShmBitmaskView(arr, wire_meta=None, handle=handle)
    handle._finalizer = weakref.finalize(view, _finalizer_release, handle)
    return view


class ShmBitmaskView(np.ndarray):
    """Zero-copy ``np.ndarray`` view over a ``GrammarBitmaskShmRing`` slot.

    On the writer side (``wire_meta is not None``), ``__reduce_ex__`` emits a
    tiny tuple calling ``_reconstruct_shm_bitmask`` so ``shm_broadcast`` never
    serializes or copies the multi-MB bitmask payload.
    Derived slices clear ``_shm_wire_meta`` and fall back to standard ndarray
    pickling so partial views are never mis-serialized as a full slot.
    """

    _shm_wire_meta: tuple[str, int, int, int, int, int, int, int] | None
    _shm_handle: ShmBitmaskHandle | None

    def __new__(
        cls,
        input_array: np.ndarray,
        *,
        wire_meta: tuple[str, int, int, int, int, int, int, int] | None = None,
        handle: ShmBitmaskHandle | None = None,
    ) -> ShmBitmaskView:
        obj = np.asarray(input_array).view(cls)
        obj._shm_wire_meta = wire_meta
        obj._shm_handle = handle
        return obj

    def __array_finalize__(self, obj: Any) -> None:
        if obj is None:
            return
        self._shm_wire_meta = None
        self._shm_handle = None

    def __reduce_ex__(self, protocol: Any) -> Any:
        if self._shm_wire_meta is not None:
            return (_reconstruct_shm_bitmask, self._shm_wire_meta)
        return super().__reduce_ex__(protocol)


def unwrap_shm_bitmask(grammar_output: Any) -> ShmBitmaskHandle | None:
    """Replace a ``ShmBitmaskView`` on ``grammar_output`` with a plain
    zero-copy ``np.ndarray`` and return its release handle (or ``None``)."""
    if grammar_output is None:
        return None
    bitmask = getattr(grammar_output, "grammar_bitmask", None)
    if not isinstance(bitmask, ShmBitmaskView):
        return None
    handle = bitmask._shm_handle
    if handle is not None:
        handle.disarm_finalizer()
    plain_view = bitmask.view(np.ndarray)
    try:
        grammar_output.grammar_bitmask = plain_view
    except AttributeError:
        object.__setattr__(grammar_output, "grammar_bitmask", plain_view)
    return handle


def _cleanup_shm_owner(shm: shared_memory.SharedMemory | None, shm_name: str) -> None:
    if shm is not None:
        _close_shm_quietly(shm)
        _unlink_shm_quietly(shm)
        return
    with contextlib.suppress(FileNotFoundError):
        try:
            tmp = _open_existing_shm_untracked(shm_name)
        except OSError as exc:
            _logger.debug("Fallback shm open(%s) failed: %s", shm_name, exc)
            return
        try:
            _unlink_shm_quietly(tmp)
        finally:
            _close_shm_quietly(tmp)


class GrammarBitmaskShmRing:
    """Creator-side POSIX ``/dev/shm`` ring owned by ``EngineCore``."""

    def __init__(
        self,
        *,
        max_rows: int,
        num_words: int,
        n_readers: int,
        n_slots: int = _DEFAULT_MIN_SLOTS,
        spin_timeout_s: float | None = None,
        shm_path: str = "/dev/shm",
        min_headroom_bytes: int = _SHM_MIN_HEADROOM_BYTES,
    ) -> None:
        import torch

        if max_rows <= 0 or num_words <= 0 or n_readers <= 0 or n_slots < 2:
            raise ValueError(
                f"Invalid ring dimensions: max_rows={max_rows}, "
                f"num_words={num_words}, n_readers={n_readers}, n_slots={n_slots}"
            )
        data_offset, slot_stride_bytes, total_bytes = _compute_ring_layout(
            n_slots, n_readers, max_rows, num_words
        )
        ok, free_bytes = _check_shm_free_space(
            total_bytes,
            shm_path=shm_path,
            min_headroom_bytes=min_headroom_bytes,
        )
        if not ok:
            raise OSError(
                f"Insufficient {shm_path} space for grammar bitmask ring: "
                f"free={free_bytes} B, need>=2*{total_bytes}+{min_headroom_bytes} B"
            )

        self.max_rows = int(max_rows)
        self.num_words = int(num_words)
        self.n_readers = int(n_readers)
        self.n_slots = int(n_slots)
        self.data_offset = data_offset
        self.slot_stride_bytes = slot_stride_bytes
        self.total_bytes = total_bytes
        self.spin_timeout_s = (
            _DEFAULT_SPIN_TIMEOUT_S if spin_timeout_s is None else float(spin_timeout_s)
        )

        shm = shared_memory.SharedMemory(create=True, size=total_bytes)
        buf = shm.buf
        assert buf is not None
        self._shm: shared_memory.SharedMemory | None = shm
        self.shm_name: str = shm.name
        self._closed = False

        self._reader_done: np.ndarray | None = np.ndarray(
            (n_slots, n_readers), dtype=np.uint64, buffer=buf, offset=0
        )
        self._reader_done.fill(0)

        self._slot_nps: list[np.ndarray] = []
        self._slot_tensors: list[torch.Tensor] = []
        for slot_idx in range(n_slots):
            offset = data_offset + slot_idx * slot_stride_bytes
            arr = np.ndarray(
                (max_rows, num_words),
                dtype=np.int32,
                buffer=buf,
                offset=offset,
            )
            arr.fill(0)  # Pre-fault physical pages at init.
            self._slot_nps.append(arr)
            self._slot_tensors.append(torch.from_numpy(arr))

        self._slot_gen: list[int] = [0] * n_slots
        self._next_slot: int = 0
        self.fallback_count: int = 0
        self.publish_count: int = 0

        self._finalizer = weakref.finalize(self, _cleanup_shm_owner, shm, self.shm_name)
        with _LIVE_RINGS_LOCK:
            _LIVE_RINGS.add(self)

        _logger.info(
            "Allocated GrammarBitmaskShmRing name=%s slots=%d readers=%d "
            "shape=(%d, %d) total=%.2f MiB",
            self.shm_name,
            self.n_slots,
            self.n_readers,
            self.max_rows,
            self.num_words,
            self.total_bytes / (1024 * 1024),
        )

    def _slot_ready(self, slot_idx: int, expected_gen: int) -> bool:
        if expected_gen == 0:
            return True
        rd = self._reader_done
        assert rd is not None
        row = rd[slot_idx]
        return all(int(row[r]) >= expected_gen for r in range(self.n_readers))

    def acquire_slot(
        self, timeout_s: float | None = None
    ) -> tuple[int, int, torch.Tensor, np.ndarray] | None:
        """Acquire the next free slot without advancing generation until publish.

        Returns ``None`` if all readers have not finished the oldest slot within
        ``timeout_s``, letting the caller fall back to a heap copy instead of
        deadlocking ``EngineCore``.
        """
        if self._closed:
            return None
        slot_idx = self._next_slot
        expected_gen = self._slot_gen[slot_idx]
        if not self._slot_ready(slot_idx, expected_gen):
            limit = self.spin_timeout_s if timeout_s is None else float(timeout_s)
            deadline = time.perf_counter() + limit
            spins = 0
            while not self._slot_ready(slot_idx, expected_gen):
                if time.perf_counter() >= deadline:
                    self.fallback_count += 1
                    if self.fallback_count == 1 or self.fallback_count % 100 == 0:
                        _logger.warning(
                            "GrammarBitmaskShmRing slot=%d still busy after %.2f ms "
                            "(expected_gen=%d, fallback_count=%d); "
                            "falling back to heap copy",
                            slot_idx,
                            limit * 1000.0,
                            expected_gen,
                            self.fallback_count,
                        )
                    return None
                spins += 1
                if spins > 32:
                    time.sleep(0.00005)
        return (
            slot_idx,
            expected_gen + 1,
            self._slot_tensors[slot_idx],
            self._slot_nps[slot_idx],
        )

    def publish_slot(self, slot_idx: int, gen: int, num_rows: int) -> ShmBitmaskView:
        """Commit ``slot_idx`` at ``gen`` and return a picklable zero-copy view."""
        if self._closed:
            raise RuntimeError("Cannot publish to a closed GrammarBitmaskShmRing")
        if num_rows < 0 or num_rows > self.max_rows:
            raise ValueError(f"num_rows={num_rows} exceeds max_rows={self.max_rows}")
        self._slot_gen[slot_idx] = gen
        self._next_slot = (slot_idx + 1) % self.n_slots
        self.publish_count += 1
        wire_meta = (
            self.shm_name,
            slot_idx,
            int(num_rows),
            self.num_words,
            self.max_rows,
            self.n_slots,
            self.n_readers,
            int(gen),
        )
        return ShmBitmaskView(
            self._slot_nps[slot_idx][:num_rows, : self.num_words],
            wire_meta=wire_meta,
            handle=None,
        )

    def slot_tensor(self, slot_idx: int) -> torch.Tensor:
        return self._slot_tensors[slot_idx]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        shm = self._shm
        self._shm = None
        self._reader_done = None
        self._slot_tensors.clear()
        self._slot_nps.clear()
        self._finalizer.detach()
        if shm is not None:
            _close_shm_quietly(shm)
            _unlink_shm_quietly(shm)


def _close_all_live_rings() -> None:
    with _LIVE_RINGS_LOCK:
        rings = list(_LIVE_RINGS)
        _LIVE_RINGS.clear()
    for ring in rings:
        ring.close()


atexit.register(_close_all_live_rings)


def ensure_shm_ring(manager: Any) -> GrammarBitmaskShmRing | None:
    """Lazily allocate ``manager._tpu_shm_ring`` if enabled and eligible."""
    ring = getattr(manager, "_tpu_shm_ring", None)
    if ring is not None and not ring._closed:
        return ring
    if getattr(manager, "_tpu_shm_ring_checked", False):
        return None
    manager._tpu_shm_ring_checked = True

    if not _is_shm_bitmask_enabled():
        return None
    vllm_config = getattr(manager, "vllm_config", None)
    if vllm_config is None:
        return None
    eligible, n_readers = _is_local_multiproc_eligible(vllm_config)
    if not eligible:
        return None

    model_cfg = getattr(vllm_config, "model_config", None)
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    if model_cfg is None or sched_cfg is None:
        return None
    get_vocab_size = getattr(model_cfg, "get_vocab_size", None)
    if not callable(get_vocab_size):
        return None
    vocab_size = int(get_vocab_size())
    max_batch_size = int(getattr(sched_cfg, "max_num_seqs", 0))
    if vocab_size <= 0 or max_batch_size <= 0:
        return None

    max_spec = _extract_max_spec_tokens(vllm_config)
    max_rows = max_batch_size * (1 + max_spec)
    num_words = math.ceil(vocab_size / 32)
    n_slots = _derived_slot_count(vllm_config)
    try:
        ring = GrammarBitmaskShmRing(
            max_rows=max_rows,
            num_words=num_words,
            n_readers=n_readers,
            n_slots=n_slots,
        )
    except OSError as exc:
        _logger.warning("Falling back to heap grammar bitmask: %s", exc)
        return None

    manager._tpu_shm_ring = ring
    return ring


def _wrap_grammar_bitmask_with_shm_ring(inner_fn: Any) -> Any:
    """Wrap a ``StructuredOutputManager.grammar_bitmask`` implementation so it
    fills directly into the ``/dev/shm`` ring slot and publishes a zero-copy
    ``ShmBitmaskView``."""

    @wraps(inner_fn)
    def grammar_bitmask_shm(
        self: Any,
        requests: Any,
        structured_output_request_ids: Any,
        scheduled_spec_decode_tokens: Any,
    ) -> Any:
        if not structured_output_request_ids:
            return None

        ring = ensure_shm_ring(self)
        if ring is None:
            return inner_fn(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        vllm_config = self.vllm_config
        max_num_spec_tokens = _extract_max_spec_tokens(vllm_config)
        is_diffusion = bool(getattr(vllm_config.model_config, "is_diffusion", False))
        mask_stride = max_num_spec_tokens + (0 if is_diffusion else 1)
        num_masks = len(structured_output_request_ids) * mask_stride

        if num_masks <= 0 or num_masks > ring.max_rows:
            return inner_fn(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )

        acquired = ring.acquire_slot()
        if acquired is None:
            # Lagging worker held all ring slots: fall back to a heap copy.
            heap_result = inner_fn(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )
            return np.array(heap_result, copy=True) if heap_result is not None else None

        slot_idx, next_gen, slot_tensor, slot_np = acquired
        prev_bitmask = self._grammar_bitmask
        self._grammar_bitmask = slot_tensor
        try:
            result = inner_fn(
                self,
                requests,
                structured_output_request_ids,
                scheduled_spec_decode_tokens,
            )
        finally:
            self._grammar_bitmask = prev_bitmask

        if result is None:
            return None
        if (
            isinstance(result, np.ndarray)
            and result.dtype == np.int32
            and result.shape == (num_masks, ring.num_words)
            and result.ctypes.data == slot_np.ctypes.data
        ):
            return ring.publish_slot(slot_idx, next_gen, num_masks)
        return result

    grammar_bitmask_shm._tpu_shm_inner = inner_fn  # type: ignore[attr-defined]
    grammar_bitmask_shm._tpu_shm_wrap_factory = _wrap_grammar_bitmask_with_shm_ring  # type: ignore[attr-defined]
    return grammar_bitmask_shm


def patch_shm_bitmask_ring() -> None:
    """Install the zero-copy ``/dev/shm`` grammar bitmask ring patch on
    ``StructuredOutputManager`` (idempotent, zero JAX imports)."""
    import vllm.v1.structured_output as structured_output_mod

    manager_cls = structured_output_mod.StructuredOutputManager
    if manager_cls.__dict__.get("_tpu_shm_bitmask_ring_patch", False):
        return

    orig_init = manager_cls.__init__
    orig_grammar_bitmask = manager_cls.grammar_bitmask
    orig_clear_backend = getattr(manager_cls, "clear_backend", None)

    @wraps(orig_init)
    def init(self: Any, vllm_config: Any, *args: Any, **kwargs: Any) -> None:
        self._tpu_shm_ring = None
        self._tpu_shm_ring_checked = False
        orig_init(self, vllm_config, *args, **kwargs)
        # If backend was already eagerly constructed (e.g., xgrammar prewarm),
        # allocate and pre-fault the shm ring now instead of on request #1.
        if getattr(self, "backend", None) is not None:
            ensure_shm_ring(self)

    manager_cls.__init__ = init  # type: ignore[method-assign]
    manager_cls.grammar_bitmask = _wrap_grammar_bitmask_with_shm_ring(  # type: ignore[method-assign]
        orig_grammar_bitmask
    )

    if callable(orig_clear_backend):

        @wraps(orig_clear_backend)
        def clear_backend(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return orig_clear_backend(self, *args, **kwargs)
            finally:
                ring = getattr(self, "_tpu_shm_ring", None)
                if ring is not None:
                    ring.close()
                    self._tpu_shm_ring = None

        manager_cls.clear_backend = clear_backend  # type: ignore[method-assign]

    manager_cls._tpu_shm_bitmask_ring_patch = True  # type: ignore[attr-defined]
