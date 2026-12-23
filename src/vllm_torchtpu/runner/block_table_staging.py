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
"""Host-only fence-aware incremental block-table staging
(`SharedFeatures.block_table_stage_inc`).

Tracks dirty rows per `BlockTable` and packs only mutated rows into a
fence-tracked pool of pinned host buffers, skipping H2D uploads on unchanged
steps and reusing warm buffers across alternating geometries (e.g. multi-chunk
`start_index` values). Lives under `runner/` (outside `_RUNTIME_CACHE_KEY_PATHS`)
so edits do not invalidate compiled TPU graphs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_torchtpu import model_features
from vllm_torchtpu.layers.core.attention_metadata import (
    _pack_and_upload,
    stage_h2d_upload,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_STAGE_INC_STATS = {
    "inc": 0,
    "full": 0,
    "pool_full": 0,
    "rows": 0,
    "logged": False,
}
_INC_LOG_EVERY = 10000
_INC_MAX_BUFS = 4


def _new_inc_buf() -> dict[str, Any]:
    return {
        "t": None,
        "flat": None,
        "geom": None,
        "n": 0,
        "pending": None,
        "views": (),
        "dev": None,
        "in_flight": False,
    }


def _inc_state(runner: Any) -> dict[str, Any]:
    st = runner.__dict__.get("_bt_inc_pool")
    if st is None:
        st = {
            "bufs": [],
            "last": None,
            "check_remaining": model_features.current().block_table_stage_inc_check,
        }
        runner.__dict__["_bt_inc_pool"] = st
    return st


def _drain_dirty_into_bufs(entries: Any, bufs: list[dict[str, Any]]) -> None:
    """Drain per-table dirty marks and propagate them to every warm buffer."""
    for _, bt, _ in entries:
        dirty_copy, dirty_all = bt.drain_dirty_rows()
        if not dirty_all and not dirty_copy:
            continue
        bt_id = id(bt)
        for buf in bufs:
            pend = buf["pending"]
            if pend is None or bt_id not in pend:
                continue
            if dirty_all:
                buf["pending"] = None
                buf["dev"] = None
            elif dirty_copy:
                pend[bt_id] |= dirty_copy
                if buf["dev"] is not None:
                    buf_start = buf["geom"][4]
                    buf_end = buf_start + buf["n"]
                    if any(buf_start <= r < buf_end for r in dirty_copy):
                        buf["dev"] = None


def _upload_inc_buf(
    runner: Any, buf: dict[str, Any], flat: torch.Tensor
) -> torch.Tensor:
    def _release_buf() -> None:
        buf["in_flight"] = False

    buf["in_flight"] = True
    try:
        staged_dev = stage_h2d_upload(runner, flat, on_release=_release_buf)
    except BaseException:
        buf["in_flight"] = False
        raise
    buf["dev"] = staged_dev
    return staged_dev


def _record_inc_stats(copied: int) -> None:
    st = _STAGE_INC_STATS
    st["inc"] += 1
    st["rows"] += copied
    if not st["logged"] or st["inc"] % _INC_LOG_EVERY == 0:
        st["logged"] = True
        logger.info(
            "Block-table staging: incremental: %d incremental packs, "
            "%d full, %d pool-full fallbacks, %d rows copied",
            st["inc"],
            st["full"],
            st["pool_full"],
            st["rows"],
        )


def _check_against_full(ctx, entries, num_reqs_padded, flat) -> None:
    """`SharedFeatures.block_table_stage_inc_check`: rebuild the full pack and
    require the incremental buffer to match it byte for byte."""
    ref = torch.zeros_like(flat)
    ref_np = ref.numpy()
    start, n = ctx.start_index, ctx.num_reqs
    offset = 0
    for _, block_table_obj, target_num_blocks in entries:
        rows = ref_np[offset : offset + num_reqs_padded * target_num_blocks].reshape(
            num_reqs_padded, target_num_blocks
        )
        rows[:n] = block_table_obj.get_numpy_array()[
            start : start + n, :target_num_blocks
        ]
        offset += num_reqs_padded * target_num_blocks
    if not torch.equal(ref, flat):
        bad = int((ref != flat).sum())
        raise RuntimeError(
            f"BT-INC: incremental block-table pack differs from the full pack in "
            f"{bad} entries (a block-table write bypassed BlockTable's methods?); "
            "disable SharedFeatures.block_table_stage_inc"
        )


def pack_and_upload_inc(
    runner: Any,
    ctx: Any,
    entries: Any,
    num_reqs_padded: int,
) -> torch.Tensor:
    """Row-incremental block-table staging pack using a fence-tracked pool of
    pinned host buffers.

    Combines per-table dirty-row tracking, zero-copy H2D uploads (picking a
    non-in-flight buffer whenever a previous upload is still pending),
    incremental handling of `num_reqs` growth/shrink within the same padded
    bucket, and upload skipping when no visible row changed.
    """
    uses_pcp = runner.pcp_manager is not None and runner.pcp_manager.uses_pcp_metadata
    if uses_pcp:
        logger.warning_once(
            "block_table_stage_inc is disabled for head-tail PCP "
            "(pcp_manager.uses_pcp_metadata=True); falling back to full pack."
        )
        return _pack_and_upload(runner, ctx, entries, num_reqs_padded)
    if ctx.position_ids_override is not None:
        return _pack_and_upload(runner, ctx, entries, num_reqs_padded)

    start, n = ctx.start_index, ctx.num_reqs
    bts = tuple(bt for _, bt, _ in entries)
    srcs = tuple(bt.get_numpy_array() for bt in bts)
    src_ptrs = tuple(s.ctypes.data for s in srcs)
    tnbs = tuple(tnb for _, _, tnb in entries)
    total = num_reqs_padded * sum(tnbs)
    geom = (
        tuple(id(bt) for bt in bts),
        src_ptrs,
        tnbs,
        num_reqs_padded,
        start,
        total,
    )

    st = _inc_state(runner)
    bufs = st["bufs"]
    _drain_dirty_into_bufs(entries, bufs)

    # Fast path: if the most recent buffer already matches this geometry and
    # num_reqs with no visible dirty rows, reuse its device tensor without
    # mutating the host buffer (safe even while in flight).
    last = st["last"]
    if (
        last is not None
        and last["geom"] == geom
        and last["pending"] is not None
        and last["n"] == n
        and last["dev"] is not None
    ):
        lo, hi = start, start + n
        pend = last["pending"]
        if not any(any(lo <= r < hi for r in pend[id(bt)]) for bt in bts):
            for d in pend.values():
                d.clear()
            if st["check_remaining"] > 0:
                st["check_remaining"] -= 1
                _check_against_full(ctx, entries, num_reqs_padded, last["flat"])
            _record_inc_stats(0)
            return last["dev"]

    # Pick a non-in-flight buffer:
    # 1. Warm buffer matching this geometry (preferring `last`).
    # 2. Allocate a new buffer while below `_INC_MAX_BUFS` so distinct
    #    geometries (e.g. alternating chunk `start_index` values) each keep
    #    their own warm buffer instead of repacking one buffer on every chunk.
    # 3. Evict an idle buffer of another geometry (preferring non-`last`).
    # 4. Fall back to full pack when all `_INC_MAX_BUFS` buffers are in flight.
    buf = None
    if (
        last is not None
        and not last["in_flight"]
        and last["geom"] == geom
        and last["pending"] is not None
    ):
        buf = last
    else:
        for cand in bufs:
            if (
                not cand["in_flight"]
                and cand["geom"] == geom
                and cand["pending"] is not None
            ):
                buf = cand
                break
    if buf is None:
        if len(bufs) < _INC_MAX_BUFS:
            buf = _new_inc_buf()
            bufs.append(buf)
        else:
            for cand in bufs:
                if not cand["in_flight"] and cand is not last:
                    buf = cand
                    break
            if buf is None and last is not None and not last["in_flight"]:
                buf = last
    if buf is None:
        _STAGE_INC_STATS["pool_full"] += 1
        logger.warning_once(
            "block_table_stage_inc: all %d/%d pool buffers are "
            "in flight; falling back to full pack.",
            len(bufs),
            _INC_MAX_BUFS,
        )
        return _pack_and_upload(runner, ctx, entries, num_reqs_padded)

    if buf["geom"] == geom and buf["pending"] is not None:
        n_b = buf["n"]
        lo = min(n, n_b)
        pend = buf["pending"]
        copied = 0
        for bt, (dst, src) in zip(bts, buf["views"]):
            d = pend[id(bt)]
            if d:
                rows = sorted(p for p in (r - start for r in d) if 0 <= p < lo)
                if len(rows) > 1:
                    idx = np.asarray(rows, dtype=np.intp)
                    dst[idx] = src[idx]
                elif rows:
                    r0 = rows[0]
                    dst[r0] = src[r0]
                copied += len(rows)
            if n > n_b:
                dst[n_b:n] = src[n_b:n]
                copied += n - n_b
            elif n < n_b:
                dst[n:n_b] = 0
        for d in pend.values():
            d.clear()
        buf["n"] = n
        flat = buf["flat"]
        if st["check_remaining"] > 0:
            st["check_remaining"] -= 1
            _check_against_full(ctx, entries, num_reqs_padded, flat)
        changed = copied > 0 or n != n_b or buf["dev"] is None
        staged_dev = _upload_inc_buf(runner, buf, flat) if changed else buf["dev"]
        st["last"] = buf
        _record_inc_stats(copied)
        return staged_dev

    # Full pack into `buf`.
    buf["dev"] = None
    t = buf["t"]
    if t is None or t.numel() < total:
        t = buf["t"] = torch.zeros(
            (total,), dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
        )
    flat = t[:total]
    flat.zero_()
    flat_np = flat.numpy()
    views = []
    offset = 0
    for (_, _, tnb), src in zip(entries, srcs):
        dst = flat_np[offset : offset + num_reqs_padded * tnb].reshape(
            num_reqs_padded, tnb
        )
        dst[:n] = src[start : start + n, :tnb]
        views.append((dst, src[start:, :tnb]))
        offset += num_reqs_padded * tnb
    buf.update(
        flat=flat,
        geom=geom,
        n=n,
        pending={id(bt): set() for bt in bts},
        views=tuple(views),
    )
    staged_dev = _upload_inc_buf(runner, buf, flat)
    st["last"] = buf
    _STAGE_INC_STATS["full"] += 1
    return staged_dev
