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
"""Ship ``NewRequestData.block_ids`` across pickle as a single int32 buffer.

Enabled via ``additional_config["tpu_newreq_blkarr"] = True`` (default off).
Invariants: engine-side readers see the scheduler's live lists; ``__reduce_ex__``
packs them into one int32 buffer at pickle time and workers unpack per-group
``array.array('i')``; non-int, int32-overflowing, empty, or non-list containers
fall back to a plain tuple of lists. See ``docs/developers_guide/newreq_blkarr.md``.
"""

from __future__ import annotations

import array
import copy
import hashlib
import inspect
from typing import TYPE_CHECKING, Any

from vllm_torchtpu.additional_config_flags import additional_config_bool
from vllm_torchtpu.additional_config_sections import NEWREQ_BLKARR_KEY
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_newreq_blkarr_patch"
# sha256 of normalized source (blank lines dropped, lines right-stripped,
# "\0" after each function) for vLLM v0.34.0 NewRequestData.from_request.
FROM_REQUEST_SHA256 = "4697db0a90704a7b3f7c3ca6b6eb1b8ccd0fe78a45ff49b4f726b1c61f41bb63"


def enabled(vllm_config: VllmConfig | None = None) -> bool:
    return additional_config_bool(vllm_config, NEWREQ_BLKARR_KEY)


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
    except (OverflowError, TypeError) as exc:
        logger.warning_once(
            "%s: falling back to plain tuple of lists (%s: %s)",
            NEWREQ_BLKARR_KEY,
            type(exc).__name__,
            str(exc),
        )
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


def patch_newreq_blkarr(vllm_config: VllmConfig | None = None) -> bool | None:
    """Wrap ``NewRequestData.from_request`` when ``tpu_newreq_blkarr`` is set."""
    if not enabled(vllm_config):
        return None
    from vllm.v1.core.sched.output import NewRequestData

    cur = NewRequestData.__dict__["from_request"].__func__
    if getattr(cur, _PATCH_FLAG, False):
        return True
    sha = source_sha256(cur)
    if sha != FROM_REQUEST_SHA256 or array.array("i").itemsize != 4:
        raise RuntimeError(
            "tpu_newreq_blkarr refused: vLLM's NewRequestData.from_request "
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
        "%s=true: new requests' block ids ship as one int32 buffer",
        NEWREQ_BLKARR_KEY,
    )
    return True
