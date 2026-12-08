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
"""Row-incremental block-table staging pack for target walks.

Controlled by ``VLLM_TPU_PAM_INCR=1`` (default off: nothing patched).

On each walk, ``attention_metadata._pack_and_upload`` packs every participating
KV cache group's rows into one flat host buffer and stages a single non-blocking
H2D upload. Under high-concurrency decode with many KV groups, full-buffer
zero-fill and per-group slicing run on every step even when only a handful of
request rows changed.

With this flag enabled, a fenced, non-dummy, non-PCP-metadata walk packs into
one of two dedicated alternating host buffers and updates only the rows that
changed since that buffer was last packed:

* Every ``BlockTable`` mutator (``append_row``, ``add_row``, ``clear_row``,
  ``move_row``, ``swap_row``, ``clear``) marks its affected rows dirty on the
  table instance.
* Each pack drains the walk's dirty rows into both buffers' pending sets, then
  updates only the dirty rows, newly grown rows, and shrunk-tail zeros in the
  selected buffer before staging the H2D upload. Alternating buffers ensures an
  in-flight async H2D never aliases the buffer being mutated.
* A full pack runs on first use of a buffer, on any geometry/table change, or
  after ``clear()``. Dummy runs, PCP-metadata walks, and walks issued while an
  input staging fence is still pending take the stock pack unchanged.

The staged bytes are byte-identical to the stock pack on every walk. Host-only;
excluded from the compile cache key.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import time
from typing import Any

import numpy as np
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LOG_EVERY = 1000
_PATCH_FLAG = "_tpu_pam_incr_patch"
_DIRTY = "_tpu_pam_dirty"
_ALL = "_tpu_pam_all"
_MUTATORS = ("append_row", "add_row", "clear_row", "move_row", "swap_row", "clear")
# sha256 of the normalized sources (blank lines dropped, lines right-stripped,
# "\0" after each function): attention_metadata._pack_and_upload and
# runner/vllm_v1/worker/block_table.py BlockTable mutators + get_cpu_tensor.
STOCK_PACK_SHA256 = "d25e2160f66f1431f26735accb4805fdb74448f5bef35d7312ca7fffef464d2a"
BLOCK_TABLE_SHA256 = "205832f889fd34771e44299e34a71d00cd814adab5a21228ec4d5c34c2738bb4"


def enabled() -> bool:
    return bool(envs.VLLM_TPU_PAM_INCR)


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


def _h2d(runner: Any, flat: torch.Tensor) -> torch.Tensor:
    if hasattr(runner, "_unfenced_h2d_sources"):
        from vllm_torchtpu.layers.core.attention_metadata import stage_h2d_upload

        return stage_h2d_upload(runner, flat)
    return flat.to(runner.device, non_blocking=True)


def _alloc(n: int) -> torch.Tensor:
    from vllm.utils.torch_utils import PIN_MEMORY

    return torch.zeros((n,), dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY)


def _new_stats() -> dict[str, int]:
    return {
        "calls": 0,
        "incr": 0,
        "full": 0,
        "fallback": 0,
        "rows": 0,
        "incr_ns": 0,
        "full_ns": 0,
    }


def _new_buf() -> dict[str, Any]:
    # geom: (tables, host tensors, target_num_blocks, num_reqs_padded,
    # start_index, total) held by this buffer, or None; n: packed num_reqs;
    # pending: source rows changed since last pack, or None (= full repack).
    return {
        "t": None,
        "old": None,
        "flat": None,
        "geom": None,
        "n": 0,
        "pending": None,
        "views": (),
    }


def _runner_state(runner: Any) -> dict[str, Any]:
    st = runner.__dict__.get("_pam_incr")
    if st is None:
        st = {
            "bufs": (_new_buf(), _new_buf()),
            "next": 0,
            "stats": _new_stats(),
        }
        runner.__dict__["_pam_incr"] = st
    return st


def _mark(bt: Any, rows: tuple[int, ...]) -> None:
    d = bt.__dict__.get(_DIRTY)
    if d is None:
        d = bt.__dict__[_DIRTY] = set()
    d.update(int(r) for r in rows)


def _install_dirty_rows(block_table_cls: Any) -> None:
    """Wrap BlockTable mutators to record dirty row indices per table instance."""
    if getattr(block_table_cls, _PATCH_FLAG, False):
        return
    orig = {name: getattr(block_table_cls, name) for name in _MUTATORS}

    @functools.wraps(orig["append_row"])
    def append_row(self: Any, block_ids: Any, row_idx: int) -> Any:
        if len(block_ids):
            _mark(self, (row_idx,))
        return orig["append_row"](self, block_ids, row_idx)

    @functools.wraps(orig["add_row"])
    def add_row(self: Any, block_ids: Any, row_idx: int) -> Any:
        _mark(self, (row_idx,))
        return orig["add_row"](self, block_ids, row_idx)

    @functools.wraps(orig["clear_row"])
    def clear_row(self: Any, row_idx: int) -> Any:
        _mark(self, (row_idx,))
        return orig["clear_row"](self, row_idx)

    @functools.wraps(orig["move_row"])
    def move_row(self: Any, src: int, tgt: int) -> Any:
        _mark(self, (src, tgt))
        return orig["move_row"](self, src, tgt)

    @functools.wraps(orig["swap_row"])
    def swap_row(self: Any, src: int, tgt: int) -> Any:
        _mark(self, (src, tgt))
        return orig["swap_row"](self, src, tgt)

    @functools.wraps(orig["clear"])
    def clear(self: Any) -> Any:
        self.__dict__[_ALL] = True
        return orig["clear"](self)

    for name, fn in zip(
        _MUTATORS, (append_row, add_row, clear_row, move_row, swap_row, clear)
    ):
        setattr(block_table_cls, name, fn)
    setattr(block_table_cls, _PATCH_FLAG, True)


def _same(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    return len(a) == len(b) and all(x is y for x, y in zip(a, b))


def _full_pack(
    b: dict[str, Any],
    entries: list[tuple[int, Any, int]],
    srcs: tuple[torch.Tensor, ...],
    n: int,
    start: int,
    npad: int,
    total: int,
    geom: tuple[Any, ...],
) -> torch.Tensor:
    """Run a full zero-fill and copy into buffer ``b`` and record numpy row views."""
    t = b["t"]
    if t is None or t.numel() < total:
        b["old"] = t  # Kept one more turn in case an upload still reads it.
        t = b["t"] = _alloc(total)
    flat = t[:total]
    flat.zero_()
    flat_np = flat.numpy()
    views = []
    offset = 0
    for (_, _, tnb), src in zip(entries, srcs):
        rows = flat[offset : offset + npad * tnb].view(npad, tnb)
        rows[:n] = src[start : start + n, :tnb]
        views.append(
            (
                flat_np[offset : offset + npad * tnb].reshape(npad, tnb),
                src.numpy()[start:, :tnb],
            )
        )
        offset += npad * tnb
    b.update(flat=flat, geom=geom, n=n, pending=set(), views=tuple(views))
    return flat


def _pack(
    st: dict[str, Any],
    ctx: Any,
    entries: list[tuple[int, Any, int]],
    npad: int,
) -> tuple[torch.Tensor, bool, int]:
    """Return ``(flat, is_full_pack, rows_copied)`` packed into the next buffer."""
    n, start = ctx.num_reqs, ctx.start_index
    bts = tuple(bt for _, bt, _ in entries)
    srcs = tuple(bt.get_cpu_tensor() for bt in bts)
    tnbs = tuple(tnb for _, _, tnb in entries)
    total = npad * sum(tnbs)
    drained: set[int] = set()
    every = False
    for bt in bts:
        d = bt.__dict__.get(_DIRTY)
        if d:
            drained |= d
            d.clear()
        if bt.__dict__.get(_ALL):
            every = True
            bt.__dict__[_ALL] = False
    bufs = st["bufs"]
    for buf in bufs:
        if every:
            buf["pending"] = None
        elif drained and buf["pending"] is not None:
            buf["pending"] |= drained
    b = bufs[st["next"]]
    st["next"] ^= 1
    g = b["geom"]
    if (
        g is None
        or b["pending"] is None
        or g[2] != tnbs
        or g[3] != npad
        or g[4] != start
        or g[5] != total
        or not _same(g[0], bts)
        or not _same(g[1], srcs)
    ):
        return (
            _full_pack(
                b,
                entries,
                srcs,
                n,
                start,
                npad,
                total,
                (bts, srcs, tnbs, npad, start, total),
            ),
            True,
            0,
        )
    n_b = b["n"]
    lo = min(n, n_b)
    rows = sorted(p for p in (r - start for r in b["pending"]) if 0 <= p < lo)
    b["pending"] = set()
    idx = np.asarray(rows, dtype=np.intp) if len(rows) > 1 else None
    for dst, src in b["views"]:
        if idx is not None:
            dst[idx] = src[idx]
        elif rows:
            dst[rows[0]] = src[rows[0]]
        if n > n_b:
            dst[n_b:n] = src[n_b:n]
        elif n < n_b:
            dst[n:n_b] = 0
    b["n"] = n
    return b["flat"], False, len(rows) + max(0, n - n_b)


def _tick(runner: Any, st: dict[str, Any]) -> None:
    s = st["stats"]
    s["calls"] += 1
    if s["calls"] % LOG_EVERY == 0:
        logger.info(
            "PAM_INCR incr=%d full=%d fallback=%d dirty_rows_mean=%.2f "
            "pack_ms_mean=%.3f full_ms_mean=%.3f rank=%s",
            s["incr"],
            s["full"],
            s["fallback"],
            s["rows"] / max(1, s["incr"]),
            s["incr_ns"] / 1e6 / max(1, s["incr"]),
            s["full_ns"] / 1e6 / max(1, s["full"]),
            getattr(runner, "_profiler_rank", None),
        )


def make_pack_and_upload(stock: Any) -> Any:
    """Wrap ``attention_metadata._pack_and_upload`` with incremental packing."""

    def _pack_and_upload(
        runner: Any,
        ctx: Any,
        entries: list[tuple[int, Any, int]],
        num_reqs_padded: int,
        *extra: Any,
    ) -> torch.Tensor:
        st = _runner_state(runner)
        s = st["stats"]
        pcp_manager = getattr(runner, "pcp_manager", None)
        uses_pcp_meta = pcp_manager is not None and bool(
            getattr(pcp_manager, "uses_pcp_metadata", False)
        )
        if (
            ctx.position_ids_override is not None
            or uses_pcp_meta
            or runner.__dict__.get("_input_staging_fence") is not None
        ):
            s["fallback"] += 1
            out = stock(runner, ctx, entries, num_reqs_padded, *extra)
            _tick(runner, st)
            return out
        t0 = time.perf_counter_ns()
        flat, full, nrows = _pack(st, ctx, entries, num_reqs_padded)
        staged_dev = _h2d(runner, flat)
        dt = time.perf_counter_ns() - t0
        if full:
            s["full"] += 1
            s["full_ns"] += dt
        else:
            s["incr"] += 1
            s["incr_ns"] += dt
            s["rows"] += nrows
        # Keep the upload-reuse cache populated without cloning: the alternating
        # buffer holds these bytes until the pack after next, and every pack
        # through here replaces _block_table_stage_prev before that.
        if len(extra) >= 2 and getattr(
            envs, "VLLM_TPU_BLOCK_TABLE_UPLOAD_REUSE", False
        ):
            table_geom, stage_key = extra[0], extra[1]
            runner._block_table_stage_prev = (table_geom, flat, staged_dev, stage_key)
        _tick(runner, st)
        return staged_dev

    setattr(_pack_and_upload, _PATCH_FLAG, True)
    _pack_and_upload.__dict__["__wrapped__"] = stock
    return _pack_and_upload


def patch_pam_incr() -> bool:
    """Install from TPUModelRunner.__init__; a no-op unless VLLM_TPU_PAM_INCR=1."""
    if not enabled():
        return False
    if envs.VLLM_TPU_BLOCK_TABLE_STAGE_INC:
        raise ValueError(
            "VLLM_TPU_PAM_INCR and VLLM_TPU_BLOCK_TABLE_STAGE_INC cannot both "
            "be enabled; choose one incremental block-table packing path."
        )
    from vllm_torchtpu.layers.core import attention_metadata as am
    from vllm_torchtpu.runner.vllm_v1.worker.block_table import BlockTable

    cur = am._pack_and_upload
    if getattr(cur, _PATCH_FLAG, False):
        return True
    sha = source_sha256(cur)
    bsha = source_sha256(
        *(getattr(BlockTable, name) for name in _MUTATORS),
        BlockTable.get_cpu_tensor,
    )
    if sha != STOCK_PACK_SHA256 or bsha != BLOCK_TABLE_SHA256:
        raise RuntimeError(
            f"VLLM_TPU_PAM_INCR refused: stock pack ({sha[:12]}, want "
            f"{STOCK_PACK_SHA256[:12]}) or BlockTable mutators ({bsha[:12]}, "
            f"want {BLOCK_TABLE_SHA256[:12]}) differ from the sources this "
            "patch targets"
        )
    _install_dirty_rows(BlockTable)
    am._pack_and_upload = make_pack_and_upload(cur)
    logger.info(
        "VLLM_TPU_PAM_INCR=1: row-incremental target-walk block-table pack in "
        "two dedicated host buffers (stats every %d packs)",
        LOG_EVERY,
    )
    return True
