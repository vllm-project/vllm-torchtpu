# SPDX-License-Identifier: Apache-2.0
"""Host PLE lookup boundary for vLLM piecewise compilation."""

import time

import numpy as np
import torch
from vllm.forward_context import get_forward_context

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

from .ple_storage import HostPLETable

logger = init_logger(__name__)


@torch.library.custom_op("qwen4_exp::host_lookup", mutates_args=())
def host_lookup(
    ids: torch.Tensor,
    local_tokens: int,
    embedding_dim: int,
    dp_size: int,
    fp8: bool,
    prefix: str,
) -> torch.Tensor:
    rows = _take_prefetch(prefix, ids, (dp_size, local_tokens, embedding_dim))
    if rows is not None:
        return rows
    layer = get_forward_context().no_compile_layers[prefix]
    table = layer.ple_embedding.ngram_embedding
    assert isinstance(table, HostPLETable)
    if not envs.VLLM_TPU_PLE_HOST_TIMING:
        raw = table.lookup_host(ids.cpu())
        return raw.reshape(dp_size, local_tokens, embedding_dim).to(
            ids.device, non_blocking=raw.is_pinned()
        )
    t0 = time.perf_counter()
    host_ids = ids.cpu()
    t1 = time.perf_counter()
    raw = table.lookup_host(host_ids)
    t2 = time.perf_counter()
    out = raw.reshape(dp_size, local_tokens, embedding_dim).to(
        ids.device, non_blocking=raw.is_pinned()
    )
    t3 = time.perf_counter()
    _timing_record(ids.numel(), t1 - t0, t2 - t1, t3 - t2)
    return out


_timing = {"n": 0, "rows": 0, "d2h": 0.0, "take": 0.0, "h2d": 0.0}


def _timing_record(rows: int, d2h: float, take: float, h2d: float) -> None:
    t = _timing
    t["n"] += 1
    t["rows"] += rows
    t["d2h"] += d2h
    t["take"] += take
    t["h2d"] += h2d
    if t["n"] % 1000 == 0:
        n = t["n"]
        logger.info(
            "PLE host lookup: %d calls, avg %.0f rows, d2h %.3f ms, take %.3f ms, "
            "h2d %.3f ms",
            n,
            t["rows"] / n,
            t["d2h"] / n * 1e3,
            t["take"] / n * 1e3,
            t["h2d"] / n * 1e3,
        )


@host_lookup.register_fake
def _host_lookup_fake(ids, local_tokens, embedding_dim, dp_size, fp8, prefix):
    return ids.new_empty(
        (dp_size, local_tokens, embedding_dim),
        dtype=torch.int8 if fp8 else torch.int16,
    )


# Split variant of host_lookup (VLLM_TPU_PLE_HOST_OVERLAP): `start` begins the
# ids' device-to-host copy and records an event; the decoder layers before the
# PLE layer are dispatched next; `finish` then waits only for that copy, so the
# host gather and the upload overlap those layers on the device instead of
# draining it. Both are graph splitting ops, run eagerly in order.
_pending: dict[str, tuple[torch.Tensor, object, torch.Tensor]] = {}
_check = {"left": envs.VLLM_TPU_PLE_HOST_OVERLAP_CHECK, "bad": 0}

# VLLM_TPU_PLE_HOST_PREFETCH (runner/ple_prefetch.py): the runner offers each
# forward's rows, uploaded before dispatch, with the int32 ids it hashed on the
# host; the forward's lookup op takes them instead of copying the device ids
# back. An offer the forward does not take is replaced by the next one.
_PREFETCHED = object()
_prefetched: dict[str, tuple[torch.Tensor, np.ndarray]] = {}
_prefetch_check = {
    "left": envs.VLLM_TPU_PLE_HOST_PREFETCH_CHECK,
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
        _pending[prefix] = (_PREFETCHED, None, ids)
        return ids.new_empty(0)
    host_ids = ids.to("cpu", non_blocking=True)
    event = torch.tpu.Event() if hasattr(torch, "tpu") else None
    if event is not None:
        event.record()
    _pending[prefix] = (host_ids, event, ids)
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
    dp_size: int,
    fp8: bool,
    prefix: str,
) -> torch.Tensor:
    """``token`` orders this after ``host_lookup_start``; ``after`` (the hidden
    state of the last layer before the PLE layer) orders it after those layers'
    dispatch."""
    host_ids, event, device_ids = _pending.pop(prefix)
    if host_ids is _PREFETCHED:
        rows, _ = _prefetched.pop(prefix)
        _check_shape(prefix, rows, (dp_size, local_tokens, embedding_dim))
        return rows
    if event is not None:
        event.synchronize()
    if _check["left"] > 0:
        # VLLM_TPU_PLE_HOST_OVERLAP_CHECK: compare the first N async copies with
        # a blocking one, so a copy the event did not cover cannot go unseen.
        _check["left"] -= 1
        if not torch.equal(host_ids, device_ids.cpu()):
            _check["bad"] += 1
        if _check["left"] == 0:
            logger.warning(
                "PLE host overlap check: %d of %d async ids copies differed",
                _check["bad"],
                envs.VLLM_TPU_PLE_HOST_OVERLAP_CHECK,
            )
    layer = get_forward_context().no_compile_layers[prefix]
    table = layer.ple_embedding.ngram_embedding
    assert isinstance(table, HostPLETable)
    raw = table.lookup_host(host_ids)
    return raw.reshape(dp_size, local_tokens, embedding_dim).to(
        after.device, non_blocking=raw.is_pinned()
    )


@host_lookup_finish.register_fake
def _host_lookup_finish_fake(
    token, after, local_tokens, embedding_dim, dp_size, fp8, prefix
):
    return after.new_empty(
        (dp_size, local_tokens, embedding_dim),
        dtype=torch.int8 if fp8 else torch.int16,
    )
