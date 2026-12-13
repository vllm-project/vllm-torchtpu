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
(one pool block of 128 tokens per column), compressed-key carrier page =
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

from vllm_torchtpu.models.qwen4_exp.experimental.kernels.pooled_qsa import (
    compressed_kernel_pages,
    compressed_slot_layout,
)
from vllm_torchtpu.models.qwen4_exp.experimental.kernels.qsa_state import (
    read_ring_and_tags,
)
from vllm_torchtpu.models.qwen4_exp.experimental.megakernel import envs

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


def ring_page_ids(ring_tables: list[Any], n_req: int) -> Any:
    """Column 0 of each layer's `[n_req * cols]` ring table (flat, as the runner hands
    it over), `[layers, n_req]` int32. One concatenate and one strided slice: a
    per-layer `[n_req, cols]` view is a relayout per layer (cols is not a lane
    multiple)."""
    size = ring_tables[0].size
    assert size % n_req == 0, "ring tables of n_req rows"
    assert all(t.size == size for t in ring_tables), "one ring table width"
    flat = jnp.concatenate([t.reshape(-1).astype(jnp.int32) for t in ring_tables])
    return flat[:: size // n_req].reshape(len(ring_tables), n_req)


def carrier_pages_per_block(pool: Any) -> int:
    """Compressed-key carrier pages (32 groups of 2 x 128 BF16 lanes) per pool block."""
    rows, width = 128 // GROUP, pool.shape[-1]
    return math.prod(pool.shape[1:]) * pool.dtype.itemsize // (rows * width * 2)


def manager_page_table(cktab: Any, mp: int, lp: int, physical: int) -> Any:
    """The per-kernel-page key table `[..., n_ck]` as a table of runs of `mp`
    consecutive
    kernel pages: entry m = `cktab[..., m * mp] // mp`, and the kernel copies pages
    `[entry * mp, entry * mp + mp)`. Exact when `mp` divides the `lp` kernel pages of a
    block
    column (`compressed_kernel_pages`: page `block * physical + slot * lp + j`, j < lp,
    so a
    column's pages are consecutive) and the block stride `physical`; refused otherwise
    (two
    block columns are not adjacent in general)."""
    assert mp > 0 and lp % mp == 0 and physical % mp == 0, (mp, lp, physical)
    assert cktab.shape[-1] % mp == 0, (cktab.shape, mp)
    return cktab[..., ::mp] // mp


def _layer_batched_tables(
    pool, tables, slots, live, ctx, n_req, nreq, pages_per_seq, n_ck, lp
):
    """`qsa_step_inputs`' per-layer table and ring prep for all layers at once
    (VLLM_TPU_MK_WHOLE_BATCHED_INPUTS): `[layers, nreq, cols]` page tables and one ring
    read for every layer's requests. Same values as the per-layer loop; 11 ring-read
    calls
    and ~200 small ops per step become a few (bench: ~216 us of the head).
    """

    def stacked(i, cols):
        t = jnp.stack(
            [_fit(tab[i].reshape(n_req, -1).astype(jnp.int32), nreq) for tab in tables]
        )
        return jnp.pad(t, ((0, 0), (0, 0), (0, max(0, cols - t.shape[2]))))[:, :, :cols]

    mtab = stacked(1, pages_per_seq)
    cols = -(-n_ck // lp)
    comp = stacked(2, cols)
    # `compressed_kernel_pages` with each layer's row slot offset.
    first = jnp.asarray(
        [
            [compressed_slot_layout(pool, cslot, GROUP)[0] * lp + j for j in range(lp)]
            for _, cslot in slots
        ],
        jnp.int32,
    )
    physical = carrier_pages_per_block(pool)
    cktab = comp[..., None] * physical + first[:, None, None, :]
    cktab = cktab.reshape(len(tables), nreq, cols * lp)
    cktab = cktab[:, :, :n_ck].astype(jnp.int32)
    from vllm_torchtpu.models.qwen4_exp.experimental import hxsmall

    hxs_trim = hxsmall.on("VLLM_TPU_HXS_GLUE_TRIM")
    ids = ring_page_ids([tab[0] for tab in tables], n_req)[:, :nreq]
    ids = jnp.pad(ids, ((0, 0), (0, nreq - ids.shape[1])))
    ids = jnp.where(live[None], ids, 0).reshape(-1)
    if hxs_trim:
        raw = hxsmall.read_ring_and_tags_padded(
            pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2
        )
        n_ids = len(tables) * nreq
        hxsmall.engage(
            "VLLM_TPU_HXS_GLUE_TRIM",
            f"whole-step inputs: one ring read of {n_ids} ids ({len(tables)} "
            f"layers x {nreq} requests, padded to "
            f"{hxsmall.ring_tag_batch_pad(n_ids)}) + one rope gather",
        )
    else:
        raw = read_ring_and_tags(pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2)
    ring = raw[0].reshape(len(tables), nreq, RING_ROWS, IDX_DIM)
    ring = jnp.where((ctx > 0)[None, :, None, None], ring, 0).astype(jnp.bfloat16)
    return mtab, cktab, ring.reshape(-1, RING_ROWS, IDX_DIM), raw


def _dedup_table_triples(
    tables: list[tuple[Any, Any, Any]],
) -> tuple[
    tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]],
    tuple[tuple[int, ...], tuple[int, ...]],
]:
    rings = tuple(tab[0] for tab in tables)
    um_seen: dict[int, int] = {}
    uc_seen: dict[int, int] = {}
    u_mains: list[Any] = []
    u_comps: list[Any] = []
    m_idx: list[int] = []
    c_idx: list[int] = []
    for _, m, c in tables:
        mk, ck = id(m), id(c)
        if mk not in um_seen:
            um_seen[mk] = len(u_mains)
            u_mains.append(m)
        if ck not in uc_seen:
            uc_seen[ck] = len(u_comps)
            u_comps.append(c)
        m_idx.append(um_seen[mk])
        c_idx.append(uc_seen[ck])
    return (rings, tuple(u_mains), tuple(u_comps)), (tuple(m_idx), tuple(c_idx))


def _layer_batched_tables_dedup(
    pool: Any,
    rings_in: Any,
    u_mains: Any,
    u_comps: Any,
    main_idx: tuple[int, ...],
    comp_idx: tuple[int, ...],
    slots: list[tuple[int, int]],
    live: Any,
    ctx: Any,
    n_req: int,
    nreq: int,
    pages_per_seq: int,
    n_ck: int,
    lp: int,
) -> tuple[Any, Any, Any, Any]:
    """Deduplicated `_layer_batched_tables` under `ROW54_FAST` (`0.0-ULP` exact)."""
    n_lay = len(rings_in)

    def fit_pad(arrs: Any, cols: int) -> Any:
        t = jnp.stack(
            [_fit(x.reshape(n_req, -1).astype(jnp.int32), nreq) for x in arrs]
        )
        return jnp.pad(t, ((0, 0), (0, 0), (0, max(0, cols - t.shape[2]))))[:, :, :cols]

    u_mtab = fit_pad(u_mains, pages_per_seq)
    if len(u_mains) == 1:
        mtab = jnp.broadcast_to(u_mtab, (n_lay, nreq, pages_per_seq))
    elif main_idx == tuple(range(n_lay)):
        mtab = u_mtab
    else:
        mtab = u_mtab[jnp.asarray(main_idx, jnp.int32)]

    cols = -(-n_ck // lp)
    u_comp = fit_pad(u_comps, cols)
    first = jnp.asarray(
        [
            [compressed_slot_layout(pool, cslot, GROUP)[0] * lp + j for j in range(lp)]
            for _, cslot in slots
        ],
        jnp.int32,
    )
    physical = carrier_pages_per_block(pool)
    u_base = u_comp[..., None] * physical
    if len(u_comps) == 1 or comp_idx == tuple(range(n_lay)):
        cktab = u_base + first[:, None, None, :]
    else:
        cktab = u_base[jnp.asarray(comp_idx, jnp.int32)] + first[:, None, None, :]
    cktab = cktab.reshape(n_lay, nreq, cols * lp)[:, :, :n_ck].astype(jnp.int32)

    from vllm_torchtpu.models.qwen4_exp.experimental import hxsmall

    hxs_trim = hxsmall.on("VLLM_TPU_HXS_GLUE_TRIM")
    ids = ring_page_ids(list(rings_in), n_req)[:, :nreq]
    ids = jnp.pad(ids, ((0, 0), (0, nreq - ids.shape[1])))
    ids = jnp.where(live[None], ids, 0).reshape(-1)
    if hxs_trim:
        raw = hxsmall.read_ring_and_tags_padded(
            pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2
        )
        n_ids = n_lay * nreq
        hxsmall.engage(
            "VLLM_TPU_HXS_GLUE_TRIM",
            f"whole-step inputs: one ring read of {n_ids} ids ({n_lay} "
            f"layers x {nreq} requests, padded to "
            f"{hxsmall.ring_tag_batch_pad(n_ids)}) + one rope gather",
        )
    else:
        raw = read_ring_and_tags(pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2)
    ring = raw[0].reshape(n_lay, nreq, RING_ROWS, IDX_DIM)
    ring = jnp.where((ctx > 0)[None, :, None, None], ring, 0).astype(jnp.bfloat16)
    return mtab, cktab, ring.reshape(-1, RING_ROWS, IDX_DIM), raw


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
    table_map: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """`{name: array}` of the stage-C QSA extras for `len(tables)` QSA layers.

    tables[o]: layer o's flat `(ring_ids, main_table, compressed_table)` as the runner
    hands
    them to the stock op; slots[o]: its `(main_slot, compressed_slot)` (-1 main slot =
    whole
    rows: head-pair offset 0). `layer_major_tables`: page tables `[layers, requests,
    cols]`
    (the indexer's `hbm_tables` form) instead of `[layers * requests, cols]`.
    `manager_pages` = N > 0: `qsa_cktab` holds one entry per run of N consecutive kernel
    pages,
    `first page // N` (`QSAFullIndexedBlock.manager_pages`); N divides a block column's
    pages.
    `ring_raw` (not a kernel input): the `(ring, tags)` rows read for `qsa_ring`, as
    `read_ring_and_tags` returns them, `[layers * nreq, ...]`; idle requests read the
    null page.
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
    row52_fast = bool(getattr(envs, "VLLM_TPU_MK_ROW52_HC_SEG_SCATTER", False))
    row54_fast = bool(getattr(envs, "VLLM_TPU_MK_WHOLESTEP_ROW54_FAST", False))
    if table_map is not None or (row54_fast and int(M) <= 8):
        if table_map is not None:
            rings_in, u_mains, u_comps = tables  # type: ignore[misc]
            main_idx, comp_idx = table_map
        else:
            (rings_in, u_mains, u_comps), (main_idx, comp_idx) = _dedup_table_triples(
                tables
            )
        mtab, cktab, ring, ring_raw = _layer_batched_tables_dedup(
            pool,
            rings_in,
            u_mains,
            u_comps,
            main_idx,
            comp_idx,
            slots,
            live,
            ctx,
            n_req,
            nreq,
            pages_per_seq,
            n_ck,
            lp,
        )
        if not layer_major_tables:
            mtab = mtab.reshape(-1, mtab.shape[-1])
            cktab = cktab.reshape(-1, cktab.shape[-1])
    elif envs.VLLM_TPU_MK_WHOLE_BATCHED_INPUTS or (
        (bool(getattr(envs, "VLLM_TPU_MK_WHOLESTEP_BS4_FAST", False)) or row52_fast)
        and int(M) <= (32 if row52_fast else 16)
    ):
        mtab, cktab, ring, ring_raw = _layer_batched_tables(
            pool, tables, slots, live, ctx, n_req, nreq, pages_per_seq, n_ck, lp
        )
        if not layer_major_tables:
            mtab = mtab.reshape(-1, mtab.shape[-1])
            cktab = cktab.reshape(-1, cktab.shape[-1])
    else:
        from vllm_torchtpu.models.qwen4_exp.experimental import hxsmall

        hxs = hxsmall.on("VLLM_TPU_HXS_GLUE_TRIM")
        mtab, cktab, rings, raws, hxs_ids = [], [], [], [], []
        for (ring_ids, main, comp), (_, cslot) in zip(tables, slots, strict=True):
            main = _fit(main.reshape(n_req, -1).astype(jnp.int32), nreq)
            comp = _fit(comp.reshape(n_req, -1).astype(jnp.int32), nreq)
            ids = _fit(ring_ids.reshape(n_req, -1)[:, 0].astype(jnp.int32), nreq)
            ids = jnp.where(live, ids, 0)
            # Columns past `pages_per_seq` / the compressed width only address contexts
            # past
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
            if hxs:
                hxs_ids.append(ids)
                continue
            raws.append(
                read_ring_and_tags(pool, ids, RING_ROWS * IDX_DIM, RING_ROWS * 2)
            )
            ring = raws[-1][0].reshape(nreq, RING_ROWS, IDX_DIM)
            rings.append(
                jnp.where((ctx > 0)[:, None, None], ring, 0).astype(jnp.bfloat16)
            )
        stack = jnp.stack if layer_major_tables else jnp.concatenate
        mtab, cktab = stack(mtab), stack(cktab)
        if hxs:
            n_lay = len(hxs_ids)
            ring_raw = hxsmall.read_ring_and_tags_padded(
                pool, jnp.concatenate(hxs_ids), RING_ROWS * IDX_DIM, RING_ROWS * 2
            )
            ring_all = ring_raw[0].reshape(n_lay, nreq, RING_ROWS, IDX_DIM)
            rings = [
                jnp.where((ctx > 0)[:, None, None], ring_all[o], 0).astype(jnp.bfloat16)
                for o in range(n_lay)
            ]
            ring = jnp.concatenate(rings)
            hxsmall.engage(
                "VLLM_TPU_HXS_GLUE_TRIM",
                f"whole-step inputs: one ring read of {n_lay * nreq} ids "
                f"({n_lay} layers x {nreq} requests, "
                f"padded to {hxsmall.ring_tag_batch_pad(n_lay * nreq)}) "
                "+ one rope gather",
            )
        else:
            ring = jnp.concatenate(rings)
            ring_raw = tuple(jnp.concatenate(x) for x in zip(*raws, strict=True))

    if manager_pages:
        cktab = manager_page_table(
            cktab, manager_pages, lp, carrier_pages_per_block(pool)
        )
    pos = _fit(positions.astype(jnp.int32), M)
    # First position of the group a verify window of T = 4 completes (stock: the group's
    # first member's position, from the step or from the ring tags).
    j0 = ctx + (GROUP - 1 - ctx % GROUP) % GROUP - (GROUP - 1)
    # Both rope row sets in one gather, then widen: converting the whole
    # [max_model_len, 128] table every step cost 64 us (bench, convert
    # f32[262144,128]); same values.
    rope = trig[jnp.concatenate([pos, jnp.maximum(j0, 0)])].astype(jnp.float32)
    return {
        "qsa_pool": pool,
        "qsa_ck": pool.reshape(-1, 128 // GROUP // 2, pool.shape[-2], pool.shape[-1]),
        "qsa_cktab": cktab,
        "qsa_nvis": lens // GROUP,
        "qsa_tail": lens % GROUP,
        "qsa_mtab": mtab,
        "qsa_off": jnp.asarray([max(m, 0) for m, _ in slots], jnp.int32),
        "qsa_scales": jnp.asarray([k_scale, v_scale], jnp.float32),
        "qsa_rope": rope[:M],
        "qsa_ctx": ctx,
        "qsa_ring": ring,
        "qsa_rope_ck": rope[M:, None, :],
        "ring_raw": ring_raw,
    }


def idx_manager_table(
    cktab: Any, pool: Any, slots: list[tuple[int, int]], max_groups: int, mp: int
) -> Any:
    """Manager-page key table (`VLLM_TPU_MK_SCORE_MP`): `cktab[..., ::mp] // mp`."""
    mp = int(mp)
    lp = pool.shape[1] // 128
    n_ck = max_groups // (128 // GROUP)
    phys = carrier_pages_per_block(pool)
    assert mp > 0 and lp % mp == 0 and n_ck % mp == 0, (
        "manager pages must divide a block's pages",
        mp,
        lp,
        n_ck,
    )
    assert phys % mp == 0, (
        "a block's physical pages must be a multiple of MP",
        phys,
        mp,
    )
    for _, cslot in slots:
        row_slot = compressed_slot_layout(pool, cslot, GROUP)[0]
        assert (row_slot * lp) % mp == 0, (
            "the layer's first page in a block must be MP-aligned",
            cslot,
            row_slot,
            lp,
            mp,
        )
    assert cktab.shape[-1] == n_ck, (cktab.shape, n_ck)
    return (cktab[..., ::mp] // mp).astype(jnp.int32)
