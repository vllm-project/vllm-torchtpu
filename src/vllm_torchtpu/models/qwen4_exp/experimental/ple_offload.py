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

# Provenance: copied from src/vllm_torchtpu/models/vllm/qwen4_exp/ple_offload.py at
# 473dda4acce94f0d133b73352ede6c9f9819a7f2.
#   Owned by models/qwen4_exp from this copy on.
"""Host PLE lookup boundary for vLLM piecewise compilation."""

from typing import Any

import numpy as np
import torch
from vllm.forward_context import get_forward_context

from vllm_torchtpu import envs as shared_envs  # experimental-env-read: ple prefetch
from vllm_torchtpu.logger import init_logger

from . import envs
from .ple_storage import HostPLETable

logger = init_logger(__name__)

# VLLM_TPU_PLE_HOST_IDS=1: compute the step's PLE table rows on the host from
# host copies of the step's inputs (stashed before forward via stash_host_ids).
_host_ids: dict[str, torch.Tensor] = {}
_host_ids_stats = {"used": 0, "fallback": 0, "checked": 0, "bad": 0}


def host_ids_enabled() -> bool:
    return bool(envs.VLLM_TPU_PLE_HOST_IDS)


def _host_ids_check_budget() -> int:
    return int(envs.VLLM_TPU_PLE_HOST_IDS_CHECK)


def stash_host_ids(prefix: str, ids: torch.Tensor) -> None:
    _host_ids[prefix] = ids


def clear_host_ids() -> None:
    _host_ids.clear()


def take_host_ids(prefix: str, ids: torch.Tensor) -> torch.Tensor | None:
    """Return stashed host ids for this lookup, or None to fall back to D2H."""
    host = _host_ids.pop(prefix, None)
    if host is None:
        return None
    st = _host_ids_stats
    if tuple(host.shape) != tuple(ids.shape) or host.dtype != ids.dtype:
        st["fallback"] += 1
        if st["fallback"] <= 3:
            logger.warning(
                "PLE host ids: stash %s %s does not match device ids %s %s; "
                "copying the device ids",
                tuple(host.shape),
                host.dtype,
                tuple(ids.shape),
                ids.dtype,
            )
        return None
    budget = _host_ids_check_budget()
    if st["checked"] < budget:
        st["checked"] += 1
        if not torch.equal(host, ids.cpu()):
            st["bad"] += 1
        if st["checked"] == budget:
            logger.warning(
                "PLE host ids check: %d of %d host ids differed from the device ids",
                st["bad"],
                budget,
            )
    st["used"] += 1
    if st["used"] in (1, 1000) or st["used"] % 10000 == 0:
        logger.info(
            "PLE host ids: %d lookups used host ids (%d fallbacks)",
            st["used"],
            st["fallback"],
        )
    return host


@torch.library.custom_op("qwen4_exp::host_lookup", mutates_args=())
def host_lookup(
    ids: torch.Tensor,
    local_tokens: int,
    embedding_dim: int,
    fp8: bool,
    prefix: str,
) -> torch.Tensor:
    rows = _take_prefetch(prefix, ids, (local_tokens, embedding_dim))
    if rows is not None:
        return rows
    layer = get_forward_context().no_compile_layers[prefix]
    table = layer.ple_embedding.ngram_embedding
    assert isinstance(table, HostPLETable)
    host_ids = take_host_ids(prefix, ids)
    raw = table.lookup_host(ids.cpu() if host_ids is None else host_ids)
    return raw.reshape(local_tokens, embedding_dim).to(
        ids.device, non_blocking=raw.is_pinned()
    )


@host_lookup.register_fake
def _host_lookup_fake(ids, local_tokens, embedding_dim, fp8, prefix):
    return ids.new_empty(
        (local_tokens, embedding_dim),
        dtype=torch.int8 if fp8 else torch.int16,
    )


# Split variant of host_lookup (VLLM_TPU_PLE_HOST_OVERLAP): `start` begins the
# ids' device-to-host copy and records an event; the decoder layers before the
# PLE layer are dispatched next; `finish` then waits only for that copy, so the
# host gather and the upload overlap those layers on the device instead of
# draining it. Both are graph splitting ops, run eagerly in order.
_pending: dict[str, tuple[Any, Any]] = {}

# VLLM_TPU_PLE_HOST_PREFETCH (runner/ple_prefetch.py): the runner offers each
# forward's rows, uploaded before dispatch, with the int32 ids it hashed on the
# host; the forward's lookup op takes them instead of copying the device ids
# back. An offer the forward does not take is replaced by the next one.
_PREFETCHED = object()
_prefetched: dict[str, tuple[torch.Tensor, np.ndarray]] = {}
_prefetch_check = {
    "left": shared_envs.VLLM_TPU_PLE_HOST_PREFETCH_CHECK,  # experimental-env-read: chk
    "done": 0,
    "bad": 0,
    "off": False,
}


def offer_prefetch(prefix: str, rows: torch.Tensor, ids: np.ndarray) -> None:
    if _prefetch_check["off"]:
        return
    _prefetched[prefix] = (rows, ids)


def drop_prefetch(prefix: str) -> bool:
    """Drops ``prefix``'s offer; returns whether one was left untaken."""
    return _prefetched.pop(prefix, None) is not None


def _check_prefetch(prefix: str, device_ids: torch.Tensor) -> bool:
    """Whether an offered prefetch serves this forward. While checks are
    left, the device ids are copied back (blocking) and compared; a mismatch
    drops the offer and turns the prefetch off."""
    entry = _prefetched.get(prefix)
    if entry is None:
        return False
    c = _prefetch_check
    if c["left"] > 0:
        c["left"] -= 1
        c["done"] += 1
        host = torch.from_numpy(entry[1])
        same = tuple(device_ids.shape) == tuple(host.shape) and torch.equal(
            device_ids.cpu().to(torch.int32), host
        )
        if not same:
            c["bad"] += 1
            c["off"] = True
            _prefetched.clear()
            logger.warning(
                "PLE host prefetch check: host ids differ from the device's on "
                "%s (shape %s vs %s); prefetch off",
                prefix,
                tuple(host.shape),
                tuple(device_ids.shape),
            )
            return False
        if c["left"] == 0:
            logger.info(
                "PLE host prefetch check: %d of %d prefetched id tensors equal "
                "the device's",
                c["done"] - c["bad"],
                c["done"],
            )
    return True


def _check_shape(prefix: str, rows: torch.Tensor, shape: tuple[int, ...]) -> None:
    if tuple(rows.shape) != shape:
        raise RuntimeError(
            f"PLE host prefetch for {prefix}: rows {tuple(rows.shape)}, the "
            f"forward expects {shape}"
        )


def _take_prefetch(
    prefix: str, device_ids: torch.Tensor, shape: tuple[int, ...]
) -> torch.Tensor | None:
    if not _check_prefetch(prefix, device_ids):
        return None
    rows, _ = _prefetched.pop(prefix)
    _check_shape(prefix, rows, shape)
    return rows


@torch.library.custom_op("qwen4_exp::host_lookup_start", mutates_args=())
def host_lookup_start(ids: torch.Tensor, prefix: str) -> torch.Tensor:
    if _check_prefetch(prefix, ids):
        _pending[prefix] = (_PREFETCHED, None)
        return ids.new_empty(0)
    host_ids = ids.to("cpu", non_blocking=True)
    event = torch.tpu.Event() if hasattr(torch, "tpu") else None
    if event is not None:
        event.record()
    _pending[prefix] = (host_ids, event)
    return ids.new_empty(0)


@host_lookup_start.register_fake
def _host_lookup_start_fake(ids, prefix):
    return ids.new_empty(0)


@torch.library.custom_op("qwen4_exp::host_lookup_finish", mutates_args=())
def host_lookup_finish(
    token: torch.Tensor,
    after: torch.Tensor,
    local_tokens: int,
    embedding_dim: int,
    fp8: bool,
    prefix: str,
) -> torch.Tensor:
    """``token`` orders this after ``host_lookup_start``; ``after`` (the hidden
    state of the last layer before the PLE layer) orders it after those layers'
    dispatch."""
    host_ids, event = _pending.pop(prefix)
    if host_ids is _PREFETCHED:
        rows, _ = _prefetched.pop(prefix)
        _check_shape(prefix, rows, (local_tokens, embedding_dim))
        return rows
    if event is not None:
        event.synchronize()
    layer = get_forward_context().no_compile_layers[prefix]
    table = layer.ple_embedding.ngram_embedding
    assert isinstance(table, HostPLETable)
    raw = table.lookup_host(host_ids)
    return raw.reshape(local_tokens, embedding_dim).to(
        after.device, non_blocking=raw.is_pinned()
    )


@host_lookup_finish.register_fake
def _host_lookup_finish_fake(token, after, local_tokens, embedding_dim, fp8, prefix):
    return after.new_empty(
        (local_tokens, embedding_dim),
        dtype=torch.int8 if fp8 else torch.int16,
    )
