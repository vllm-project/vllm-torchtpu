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
"""Whole-step kernel QSA inputs from the runner's metadata, with the stock addressing.

Builds, inside the whole-step JAX callable and before the kernel, the stage-C extra
inputs
(`wholestep.inputs.EXTRA_NAMES_C`) of every QSA layer from what the stock `_pooled_qsa`
receives: the unified pool, per-layer `(ring_ids, main_table, compressed_table)` flat
block
tables, `(main_slot, compressed_slot)`, the rope cache, positions, `query_start_loc` and
the
context lengths. Every address is the stock formula: main KV page = `main_table[req,
col]`
(one pool block of `pool.shape[1]` tokens per column), compressed-key carrier page =
`compressed_table[req, col] * physical_pages + slot` (`pooled_qsa.select_blocks`), ring
and
tags read with `qsa_state.read_ring_and_tags`.

Rows: request `q` owns kernel rows `q*T .. q*T+T-1` (uniform verify windows, as the
eligibility check guarantees); per-layer tables are flattened `row = layer * nreq + q`.
"""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp
import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp.fused_kv_write import read_ring_and_tags_concurrent
from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import compressed_kernel_pages
from vllm_torchtpu.kernels.qwen4_exp.qsa_state import read_ring_and_tags

from .qwen38_wholestep_inputs_kernel import fused_inputs_supported, fused_step_inputs

RING_ROWS = 8  # newest positions kept per request (lane = position % 8), >= ratio
IDX_DIM = 128
GROUP = 4  # compress ratio


def _fit(x: Any, n: int) -> Any:
    """Rows (requests / positions) padded or cropped to the kernel's static count.
    Cropping only
    drops padding rows: the driver calls the kernel for steps whose requests fit its
    bucket."""
    x = x[:n]
    if x.shape[0] < n:
        x = jnp.pad(x, ((0, n - x.shape[0]),) + ((0, 0),) * (x.ndim - 1))
    return x


def select_stack(xs: list[Any]) -> Any:
    """`[len(xs), size]` of the flat arrays `xs` (one dtype and size), built by a select
    per array: one fusion, which XLA folds into its consumer. A stack or concatenate
    of separate operands costs a dynamic-update-slice (or, for a 1-D operand whose
    tiling differs from a row's, a relayout) per operand."""
    size, dtype = xs[0].size, xs[0].dtype
    assert all(x.size == size and x.dtype == dtype for x in xs), "one size and dtype"
    index = np.arange(len(xs))[:, None]  # trace-time row masks: constants, no ops
    out = jnp.zeros((len(xs), size), dtype)
    for i, x in enumerate(xs):
        out = jnp.where(index == i, x.reshape(1, -1), out)
    return out


def writer_page_lookups(
    tables: list[tuple[Any, Any, Any]],
    context: Any,
    nreq: int,
    block: int,
    *,
    dcp: tuple[Any, int] | None = None,
    null_page: int = 0,
) -> Any:
    """int32 `[3, layers, nreq]`: per layer and request row `q`, the main table's
    entries at block columns `context // block` and the next one, then the compressed
    table's at the column of `context // T * T + T - 1` (the position that completes
    the request's group in a verify window of T = GROUP), each column clamped as a
    gather clamps it; rows past the runner's are 0. Under `dcp=(rank, size)`, main
    pages not owned by `rank` are set to `null_page`. The verify writer's page lookups
    (`qwen38_wholestep_cache._verify_writes`): a one-hot sum over the whole flat tables
    (one nonzero term), so no slice of them is shared with the prep above."""
    n_req = len(context)
    ctx = _fit(context.astype(jnp.int32), nreq)
    last = ctx - ctx % GROUP + GROUP - 1

    def lookup(tabs, col):
        width = tabs[0].size // n_req
        at = jnp.arange(nreq) * width + jnp.minimum(col, width - 1)
        hit = jnp.arange(tabs[0].size)[None] == at[:, None]
        stacked = select_stack([t.astype(jnp.int32) for t in tabs])
        return jnp.sum(jnp.where(hit[None], stacked[:, None], 0), axis=2)

    mains, comps = [t[1] for t in tables], [t[2] for t in tables]
    b0 = ctx // block
    b1 = b0 + 1
    if dcp is not None:
        rank, size = dcp
        rk = jnp.asarray(rank, jnp.int32).reshape(())
        p0 = jnp.where((b0 % size == rk)[None, :], lookup(mains, b0 // size), null_page)
        p1 = jnp.where((b1 % size == rk)[None, :], lookup(mains, b1 // size), null_page)
    else:
        p0 = lookup(mains, b0)
        p1 = lookup(mains, b1)
    return jnp.stack([p0, p1, lookup(comps, last // block)])


def ring_page_ids(ring_tables: list[Any], n_req: int, rows: int) -> Any:
    """Column 0 of the first `rows` requests of each layer's `[n_req * cols]` ring table
    (flat, as the runner hands it over), `[layers, rows]` int32: `select_stack`, then
    a strided slice (a `[rows, cols]` view is a relayout, cols is not a lane
    multiple)."""
    assert ring_tables[0].size % n_req == 0 and rows <= n_req, "tables of n_req rows"
    cols = ring_tables[0].size // n_req
    stacked = select_stack([t.astype(jnp.int32) for t in ring_tables])
    return stacked[:, : rows * cols : cols]


def carrier_pages_per_block(pool: Any) -> int:
    """Compressed-key carrier pages (32 groups of 2 x 128 BF16 lanes) per pool block."""
    rows, width = 128 // GROUP, pool.shape[-1]
    return math.prod(pool.shape[1:]) * pool.dtype.itemsize // (rows * width * 2)


def manager_page_table(cktab: Any, mp: int, lp: int, physical: int) -> Any:
    """The per-kernel-page key table `[..., n_ck]` as a table of runs of `mp` consecutive
    kernel pages: entry m = `cktab[..., m * mp] // mp`, and the kernel copies pages
    `[entry * mp, entry * mp + mp)`. Exact when `mp` divides the `lp` kernel pages of a block
    column (`compressed_kernel_pages`: page `block * physical + slot * lp + j`, j < lp, so a
    column's pages are consecutive) and the block stride `physical`; refused otherwise (two
    block columns are not adjacent in general)."""
    assert mp > 0 and lp % mp == 0 and physical % mp == 0, (mp, lp, physical)
    assert cktab.shape[-1] % mp == 0, (cktab.shape, mp)
    return cktab[..., ::mp] // mp


def _layer_batched_tables(
    pool, tables, slots, live, ctx, n_req, nreq, pages_per_seq, n_ck, lp, ring_ids=None
):
    """`qsa_step_inputs`' per-layer table and ring prep for all layers at once
    (VLLM_TPU_MK_WHOLE_BATCHED_INPUTS): `[layers, nreq, cols]` page tables and one ring
    read for every layer's requests. Same values as the per-layer loop; 11 ring-read calls
    and ~200 small ops per step become a few (xprof j-30c70bee: ~216 us of the head).
    """

    def stacked(i, cols):
        t = jnp.stack(
            [_fit(tab[i].reshape(n_req, -1).astype(jnp.int32), nreq) for tab in tables]
        )
        return jnp.pad(t, ((0, 0), (0, 0), (0, max(0, cols - t.shape[2]))))[:, :, :cols]

    mtab = stacked(1, pages_per_seq)
    cols = -(-n_ck // lp)
    comp = stacked(2, cols)
    # `compressed_kernel_pages` with each layer's slot offset.
    first = jnp.asarray(
        [[cslot * lp + j for j in range(lp)] for _, cslot in slots], jnp.int32
    )
    physical = carrier_pages_per_block(pool)
    cktab = comp[..., None] * physical + first[:, None, None, :]
    cktab = cktab.reshape(len(tables), nreq, cols * lp)
    cktab = cktab[:, :, :n_ck].astype(jnp.int32)
    if ring_ids is None:
        ring_ids = ring_page_ids([tab[0] for tab in tables], n_req, min(n_req, nreq))
    ids = ring_ids
    ids = jnp.pad(ids, ((0, 0), (0, nreq - ids.shape[1])))
    ids = jnp.where(live[None], ids, 0).reshape(-1)
    if envs.VLLM_TPU_MK_WHOLE_RING_READ_CONCURRENT:  # zeroed in the reader
        ring, tags = read_ring_and_tags_concurrent(
            pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2, context=ctx
        )
    else:
        ring, tags = read_ring_and_tags(pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2)
        ring = ring.reshape(len(tables), nreq, RING_ROWS, IDX_DIM)
        ring = jnp.where((ctx > 0)[None, :, None, None], ring, 0).astype(jnp.bfloat16)
    return mtab, cktab, ring.reshape(-1, RING_ROWS, IDX_DIM), tags


def qsa_step_inputs(
    pool: Any,
    tables: list[tuple[Any, Any, Any]],
    slots: list[tuple[int, int]],
    trig: Any,
    positions: Any,
    starts: Any,
    context: Any,
    *,
    M: int,
    T: int,
    pages_per_seq: int,
    max_groups: int,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    layer_major_tables: bool = False,
    manager_pages: int = 0,
    ring_ids: Any = None,
    writer_pages: bool = False,
    dcp: tuple[Any, int] | None = None,
) -> dict[str, Any]:
    """`{name: array}` of the stage-C QSA extras for `len(tables)` QSA layers.

    tables[o]: layer o's flat `(ring_ids, main_table, compressed_table)` as the runner
    hands
    them to the stock op; slots[o]: its `(main_slot, compressed_slot)` (-1 main slot =
    whole
    rows: head-pair offset 0). `layer_major_tables`: page tables `[layers, requests,
    cols]`
    (the indexer's `hbm_tables` form) instead of `[layers * requests, cols]`.
    `manager_pages` = N > 0: `qsa_cktab` holds one entry per run of N consecutive kernel pages,
    `first page // N` (`QSAFullIndexedBlock.manager_pages`); N divides a block column's pages.
    `ring_ids`: these layers' `ring_page_ids(..., n_req, min(n_req, M // T))`, when the
    caller shares one stack among several calls (batched inputs only; unused by
    VLLM_TPU_MK_WHOLE_INPUTS_KERNEL, which reads the ring tables itself).
    `rope_rows` (not a kernel input): `trig[positions]` padded to M rows, `qsa_rope`
    before its widening, for the cache writer's key rope.
    `ring_tags` (not a kernel input): the tags read with `qsa_ring`'s rows, as
    `read_ring_and_tags` returns them, `[layers * nreq, ...]`; idle requests read the
    null page.
    `writer_pages` (not a kernel input, when asked for): `writer_page_lookups`.
    """
    n_req = len(context)
    nreq = M // T
    ctx = _fit(context.astype(jnp.int32), nreq)
    q_len = _fit((starts[1:] - starts[:-1]).astype(jnp.int32), nreq)
    live = q_len > 0
    # Rows: lengths seen by verify row t of request q = context + t + 1 (0 for idle
    # requests).
    t = jnp.arange(T, dtype=jnp.int32)
    lens = jnp.where(live[:, None], ctx[:, None] + t[None] + 1, 0).reshape(M)
    n_ck = max_groups // (128 // GROUP)
    # Carrier (kernel) pages per block-table column: a pool block of `pool.shape[1]`
    # tokens
    # holds `pool.shape[1] // 128` pages of 32 groups for this layer (served 512-token
    # blocks:
    # 4). Addressed by `pooled_qsa.compressed_kernel_pages`, the stock selection's own
    # mapping.
    lp = pool.shape[1] // 128
    ring_kw = dict(ring_elements=RING_ROWS * IDX_DIM, tag_elements=RING_ROWS * 2)
    # Shapes the kernel does not take (tables or caps off whole 128-lane rows, e.g. a
    # 32K cap) keep the XLA paths.
    kernel = envs.VLLM_TPU_MK_WHOLE_INPUTS_KERNEL and fused_inputs_supported(
        pool,
        tables,
        trig,
        n_req,
        nreq=nreq,
        pages_per_seq=pages_per_seq,
        n_ck=n_ck,
        lp=lp,
        **ring_kw,
    )
    if kernel:
        fused = fused_step_inputs(
            pool,
            tables,
            [cslot for _, cslot in slots],
            trig,
            positions,
            starts,
            context,
            T=T,
            nreq=nreq,
            pages_per_seq=pages_per_seq,
            n_ck=n_ck,
            lp=lp,
            physical=carrier_pages_per_block(pool),
            group=GROUP,
            writer_pages=writer_pages,
            **ring_kw,
        )
        mtab, cktab, ring, ring_tags = (
            fused[k] for k in ("mtab", "cktab", "ring", "ring_tags")
        )
        if not layer_major_tables:
            mtab = mtab.reshape(-1, mtab.shape[-1])
            cktab = cktab.reshape(-1, cktab.shape[-1])
    elif envs.VLLM_TPU_MK_WHOLE_BATCHED_INPUTS:
        mtab, cktab, ring, ring_tags = _layer_batched_tables(
            pool,
            tables,
            slots,
            live,
            ctx,
            n_req,
            nreq,
            pages_per_seq,
            n_ck,
            lp,
            ring_ids,
        )
        if not layer_major_tables:
            mtab = mtab.reshape(-1, mtab.shape[-1])
            cktab = cktab.reshape(-1, cktab.shape[-1])
    else:
        mtab, cktab, rings, raws = [], [], [], []
        for (ring_ids, main, comp), (_, cslot) in zip(tables, slots, strict=True):
            main = _fit(main.reshape(n_req, -1).astype(jnp.int32), nreq)
            comp = _fit(comp.reshape(n_req, -1).astype(jnp.int32), nreq)
            ids = _fit(ring_ids.reshape(n_req, -1)[:, 0].astype(jnp.int32), nreq)
            ids = jnp.where(live, ids, 0)
            # Columns past `pages_per_seq` / the compressed width only address contexts past
            # `wholecap`, which the driver routes to stock (`_whole_eligible`); padding
            # covers
            # tables narrower than the cap.
            mtab.append(
                jnp.pad(main, ((0, 0), (0, max(0, pages_per_seq - main.shape[1]))))[
                    :, :pages_per_seq
                ]
            )
            cols = -(-n_ck // lp)
            comp = jnp.pad(comp, ((0, 0), (0, max(0, cols - comp.shape[1]))))[:, :cols]
            pages = compressed_kernel_pages(comp, pool, cslot, GROUP).reshape(
                nreq, cols * lp
            )
            cktab.append(pages[:, :n_ck].astype(jnp.int32))
            raws.append(
                read_ring_and_tags(pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2)
            )
            ring = raws[-1][0].reshape(nreq, RING_ROWS, IDX_DIM)
            rings.append(
                jnp.where((ctx > 0)[:, None, None], ring, 0).astype(jnp.bfloat16)
            )
        stack = jnp.stack if layer_major_tables else jnp.concatenate
        mtab, cktab, ring = stack(mtab), stack(cktab), jnp.concatenate(rings)
        ring_tags = jnp.concatenate([tags for _, tags in raws])

    if manager_pages:
        cktab = manager_page_table(
            cktab, manager_pages, lp, carrier_pages_per_block(pool)
        )
    if kernel:
        nvis, tail, ctx, rope, rope_rows = (
            fused[k] for k in ("nvis", "tail", "ctx", "rope", "rope_rows")
        )
    else:
        nvis, tail = lens // GROUP, lens % GROUP
        pos = _fit(positions.astype(jnp.int32), M)
        # First position of the group a verify window of T = 4 completes (stock: the
        # group's first member's position, from the step or from the ring tags).
        j0 = ctx + (GROUP - 1 - ctx % GROUP) % GROUP - (GROUP - 1)
        # Both rope row sets in one gather, then widen: converting the whole
        # [max_model_len, 128] table every step cost 64 us (xprof j-1e002dca, convert
        # f32[262144,128]); same values.
        rope_rows = trig[jnp.concatenate([pos, jnp.maximum(j0, 0)])]
        rope = rope_rows.astype(jnp.float32)
    extra = {}
    if writer_pages:
        extra["writer_pages"] = (
            fused["writer_pages"]
            if (kernel and dcp is None)
            else writer_page_lookups(
                tables, context, nreq, pool.shape[1], dcp=dcp, null_page=len(pool)
            )
        )
    return {
        **extra,
        "qsa_pool": pool,
        "qsa_ck": pool.reshape(-1, 128 // GROUP // 2, pool.shape[-2], pool.shape[-1]),
        "qsa_cktab": cktab,
        "qsa_nvis": nvis,
        "qsa_tail": tail,
        "qsa_mtab": mtab,
        "qsa_off": jnp.asarray([max(m, 0) for m, _ in slots], jnp.int32),
        "qsa_scales": jnp.asarray([k_scale, v_scale], jnp.float32),
        "qsa_rope": rope,  # the M rows' then the requests' groups' (`rope_rows`)
        "qsa_ctx": ctx,
        "qsa_ring": ring,
        "ring_tags": ring_tags,
        "rope_rows": rope_rows[:M],
    }
