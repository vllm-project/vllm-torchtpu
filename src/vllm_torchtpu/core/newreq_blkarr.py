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
import hashlib
import inspect
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_newreq_blkarr_patch"
# sha256 of normalized sources (blank lines dropped, lines right-stripped,
# "\0" after each function): vLLM v0.34.0 NewRequestData.from_request, and
# vllm_torchtpu.runner.vllm_v1.worker InputBatch.add_request / BlockTable /
# MultiGroupBlockTable / GPUModelRunner._update_states.
FROM_REQUEST_SHA256 = "4697db0a90704a7b3f7c3ca6b6eb1b8ccd0fe78a45ff49b4f726b1c61f41bb63"
ADD_REQUEST_SHA256 = "9f2851de055dfe0de53c9e4a29350ca4f8f618377b90b09c9855cf79a5f88db4"
WORKER_DEPS_SHA256 = "940d4bdad9c63c2b5d059c8c26750eed930bfa8e06d021bc516ef8cf78f774c3"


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
    return tuple(out)


def _pack(
    groups: tuple[Any, ...],
) -> tuple[array.array | None, tuple[int, ...] | None]:
    """Pack live block-id lists into ``(array('i'), lengths)`` or ``(None, None)``."""
    buf = array.array("i")
    try:
        for ids in groups:
            buf.fromlist(ids)
    except (OverflowError, TypeError):
        return None, None
    if not buf:
        return None, None
    return buf, tuple(len(ids) for ids in groups)


class PackedBlockIds(tuple):
    """Tuple subclass holding the scheduler's live block-id lists.

    Pickling packs the live lists into one int32 buffer at serialization time.
    """

    __slots__ = ()

    def __reduce_ex__(self, protocol: Any) -> Any:
        buf, lens = _pack(self)
        if buf is None:
            return (tuple, (list(self),))
        return (unpack_block_ids, (buf.tobytes(), lens))

    def __reduce__(self) -> Any:
        return self.__reduce_ex__(2)

    def __copy__(self) -> PackedBlockIds:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> PackedBlockIds:
        return PackedBlockIds(copy.deepcopy(ids, memo) for ids in self)


def new_request_data(data: Any) -> Any:
    """Wrap ``data.block_ids`` in ``PackedBlockIds`` when eligible."""
    ids = data.block_ids
    if type(ids) is tuple and all(type(g) is list for g in ids) and any(ids):
        data.block_ids = PackedBlockIds(ids)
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
        "VLLM_TPU_NEWREQ_BLKARR=1: new requests' block ids ship as one int32 buffer"
    )
    return True
