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
"""Ships a new request's block ids to workers as a single int32 buffer.

Controlled by ``VLLM_TPU_NEWREQ_BLKARR=1`` (default off: nothing patched).

A ``NewRequestData`` carries one Python int list per KV cache group. Pickling
and unpickling thousands of Python ints per admitted request adds substantial
CPU overhead on both engine core and workers, and ``BlockTable.append_row``
converts each list element-by-element to int32.

With this flag enabled, ``NewRequestData.from_request`` wraps the scheduler's
live block-id lists in ``PackedBlockIds`` (a ``tuple`` subclass). Engine-side
readers see the scheduler's live lists directly; only ``__reduce_ex__`` packs
them at pickle time into a single int32 buffer plus per-group lengths. Workers
reconstruct a tuple of ``array.array('i')`` objects that ``BlockTable.append_row``
copies via the buffer protocol and ``GPUModelRunner._update_states`` extends
in place.

Fallbacks (ships as a plain tuple of lists): non-int or int32-overflowing id,
empty block table, or non-tuple-of-lists container.

Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import array
import copy
import functools
import hashlib
import inspect
import time
import weakref
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LOG_EVERY = 500
_PATCH_FLAG = "_tpu_newreq_blkarr_patch"
# sha256 of normalized sources (blank lines dropped, lines right-stripped,
# "\0" after each function): vLLM v0.34.0 NewRequestData.from_request, and
# vllm_torchtpu.runner.vllm_v1.worker InputBatch.add_request / BlockTable /
# MultiGroupBlockTable / GPUModelRunner._update_states.
FROM_REQUEST_SHA256 = "4697db0a90704a7b3f7c3ca6b6eb1b8ccd0fe78a45ff49b4f726b1c61f41bb63"
ADD_REQUEST_SHA256 = "9f2851de055dfe0de53c9e4a29350ca4f8f618377b90b09c9855cf79a5f88db4"
WORKER_DEPS_SHA256 = "940d4bdad9c63c2b5d059c8c26750eed930bfa8e06d021bc516ef8cf78f774c3"

_state: dict[str, Any] = {"runner": None}


def _new_stats() -> dict[str, int]:
    return {
        "calls": 0,
        "wrapped": 0,
        "packed": 0,
        "ids": 0,
        "bytes": 0,
        "pack_ns": 0,
        "fallback": 0,
        "overflow": 0,
        "empty": 0,
        "type": 0,
    }


def _new_wstats() -> dict[str, int]:
    return {
        "adds": 0,
        "packed_adds": 0,
        "list_adds": 0,
        "packed_ns": 0,
        "list_ns": 0,
        "unpacked": 0,
        "unpacked_ids": 0,
    }


stats: dict[str, int] = _new_stats()
wstats: dict[str, int] = _new_wstats()


def enabled() -> bool:
    return bool(envs.VLLM_TPU_NEWREQ_BLKARR)


def source_sha256(*fns: Any) -> str:
    h = hashlib.sha256()
    for fn in fns:
        src = inspect.getsource(inspect.unwrap(fn))
        h.update(
            "\n".join(
                line.rstrip() for line in src.splitlines() if line.strip()
            ).encode()
        )
        h.update(b"\0")
    return h.hexdigest()


def unpack_block_ids(buf: bytes, lens: tuple[int, ...]) -> tuple[array.array, ...]:
    """Reconstruct one int32 ``array.array`` per KV cache group on the worker."""
    a = array.array("i")
    a.frombytes(buf)
    out = []
    off = 0
    for n in lens:
        out.append(a[off : off + n])
        off += n
    w = wstats
    w["unpacked"] += 1
    w["unpacked_ids"] += len(a)
    return tuple(out)


def _pack(groups: tuple[Any, ...]) -> tuple[array.array | None, Any]:
    """Pack live block-id lists into ``(array('i'), lengths)`` or ``(None, reason)``."""
    buf = array.array("i")
    try:
        for ids in groups:
            buf.fromlist(ids)
    except OverflowError:
        return None, "overflow"
    except TypeError:
        return None, "type"
    if not buf:
        return None, "empty"
    return buf, tuple(len(ids) for ids in groups)


class PackedBlockIds(tuple):
    """Tuple subclass holding the scheduler's live block-id lists.

    Pickling packs the live lists into one int32 buffer at serialization time.
    """

    __slots__ = ()

    def __reduce_ex__(self, protocol: Any) -> Any:
        s = stats
        t0 = time.perf_counter_ns()
        buf, lens = _pack(self)
        if buf is None:
            s["fallback"] += 1
            s[lens] += 1
            return (tuple, (list(self),))
        payload = buf.tobytes()
        s["pack_ns"] += time.perf_counter_ns() - t0
        s["packed"] += 1
        s["ids"] += len(buf)
        s["bytes"] += len(payload)
        return (unpack_block_ids, (payload, lens))

    def __reduce__(self) -> Any:
        return self.__reduce_ex__(2)

    def __copy__(self) -> PackedBlockIds:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> PackedBlockIds:
        return PackedBlockIds(copy.deepcopy(ids, memo) for ids in self)


def _tick() -> None:
    s = stats
    if s["calls"] % LOG_EVERY == 0:
        logger.info(
            "NEWREQ_BLKARR side=engine calls=%d wrapped=%d packed=%d bytes=%d "
            "fallback=%d overflow=%d empty=%d type=%d ids_mean=%.0f "
            "pack_us_mean=%.1f",
            s["calls"],
            s["wrapped"],
            s["packed"],
            s["bytes"],
            s["fallback"],
            s["overflow"],
            s["empty"],
            s["type"],
            s["ids"] / max(1, s["packed"]),
            s["pack_ns"] / 1e3 / max(1, s["packed"]),
        )


def new_request_data(data: Any) -> Any:
    """Wrap ``data.block_ids`` in ``PackedBlockIds`` when eligible."""
    s = stats
    s["calls"] += 1
    ids = data.block_ids
    if type(ids) is not tuple or not all(type(g) is list for g in ids):
        s["fallback"] += 1
        s["type"] += 1
    elif not any(ids):
        s["fallback"] += 1
        s["empty"] += 1
    else:
        data.block_ids = PackedBlockIds(ids)
        s["wrapped"] += 1
    _tick()
    return data


def patch_newreq_blkarr() -> bool | None:
    """Install the engine_core patch; a no-op unless VLLM_TPU_NEWREQ_BLKARR=1."""
    if not enabled():
        return None
    from vllm.v1.core.sched.output import NewRequestData

    cur = NewRequestData.__dict__["from_request"].__func__
    if getattr(cur, _PATCH_FLAG, False):
        return True
    sha = source_sha256(cur)
    if sha != FROM_REQUEST_SHA256 or array.array("i").itemsize != 4:
        raise RuntimeError(
            "VLLM_TPU_NEWREQ_BLKARR refused: vLLM's NewRequestData.from_request "
            f"({sha[:12]}, want {FROM_REQUEST_SHA256[:12]}) differs from the "
            "source this patch targets, or array('i') is not 4 bytes "
            f"({array.array('i').itemsize})"
        )

    def from_request(cls: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        return new_request_data(cur(cls, request, *args, **kwargs))

    setattr(from_request, _PATCH_FLAG, True)
    from_request.__dict__["__wrapped__"] = cur
    NewRequestData.from_request = classmethod(from_request)  # type: ignore[assignment]
    logger.info(
        "VLLM_TPU_NEWREQ_BLKARR=1: new requests' block ids ship as one int32 "
        "buffer (engine stats every %d new requests)",
        LOG_EVERY,
    )
    return True


def _rank() -> Any:
    ref = _state["runner"]
    runner = ref() if ref is not None else None
    return getattr(runner, "_profiler_rank", None)


def make_add_request(stock: Any) -> Any:
    """Wrap ``InputBatch.add_request`` to count and time packed vs list adds."""

    @functools.wraps(stock)
    def add_request(self: Any, request: Any) -> Any:
        ids = request.block_ids
        packed = bool(ids) and type(ids[0]) is array.array
        t0 = time.perf_counter_ns()
        out = stock(self, request)
        dt = time.perf_counter_ns() - t0
        w = wstats
        w["adds"] += 1
        if packed:
            w["packed_adds"] += 1
            w["packed_ns"] += dt
        else:
            w["list_adds"] += 1
            w["list_ns"] += dt
        if w["adds"] % LOG_EVERY == 0:
            logger.info(
                "NEWREQ_BLKARR side=worker adds=%d packed_adds=%d list_adds=%d "
                "packed_add_us_mean=%.1f list_add_us_mean=%.1f unpacked=%d "
                "unpacked_ids_mean=%.0f rank=%s",
                w["adds"],
                w["packed_adds"],
                w["list_adds"],
                w["packed_ns"] / 1e3 / max(1, w["packed_adds"]),
                w["list_ns"] / 1e3 / max(1, w["list_adds"]),
                w["unpacked"],
                w["unpacked_ids"] / max(1, w["unpacked"]),
                _rank(),
            )
        return out

    setattr(add_request, _PATCH_FLAG, True)
    return add_request


def patch_worker(runner: Any = None) -> bool:
    """Install worker-side validation and stats wrapper from TPUModelRunner.__init__."""
    if not enabled():
        return False
    from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
        BlockTable,
        MultiGroupBlockTable,
    )
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch
    from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner

    if runner is not None:
        try:
            _state["runner"] = weakref.ref(runner)
        except TypeError:
            _state["runner"] = lambda: runner
    cur = InputBatch.add_request
    if getattr(cur, _PATCH_FLAG, False):
        return True
    asha = source_sha256(cur)
    dsha = source_sha256(
        BlockTable.append_row,
        BlockTable.add_row,
        MultiGroupBlockTable.append_row,
        MultiGroupBlockTable.add_row,
        GPUModelRunner._update_states,
    )
    if asha != ADD_REQUEST_SHA256 or dsha != WORKER_DEPS_SHA256:
        raise RuntimeError(
            "VLLM_TPU_NEWREQ_BLKARR refused: InputBatch.add_request "
            f"({asha[:12]}, want {ADD_REQUEST_SHA256[:12]}) or worker block-id "
            f"readers ({dsha[:12]}, want {WORKER_DEPS_SHA256[:12]}) differ "
            "from the sources this patch targets"
        )
    InputBatch.add_request = make_add_request(cur)  # type: ignore[method-assign]
    logger.info(
        "VLLM_TPU_NEWREQ_BLKARR=1: worker admissions counted by block-id "
        "container (worker stats every %d adds)",
        LOG_EVERY,
    )
    return True
