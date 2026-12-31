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
"""`qsa_step_inputs`' tables, lengths, RoPE rows and ring read as one Pallas call.

`fused_step_inputs` returns what the batched XLA path (`_layer_batched_tables` + the
length and RoPE prep) does, from the runner's flat tables: integer index math and
copies only (the RoPE rows' BF16 -> F32 widening is exact), so the values are
identical. The ring page ids come from the ring tables in SMEM, so the ring DMAs follow
the table DMAs in one kernel instead of a chain of small XLA ops and two calls.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import typed_ldst
from vllm_torchtpu.kernels.qwen4_exp.cache_regions import region_rows

LANES = 128
RING_TABLE_SMEM_BYTES = 256 * 1024  # a quarter of tpu7x SMEM (served: 24 KiB at M = 64)
TRIG_TILE = 8  # rows of a 16-bit HBM tile
_RING_TABS, _TABLES, _TRIG, _RING, _OUT = range(5)  # DMA semaphores


def fused_inputs_supported(
    pool: Any,
    tables: list[tuple[Any, Any, Any]],
    trig: Any,
    n_req: int,
    *,
    nreq: int,
    pages_per_seq: int,
    n_ck: int,
    lp: int,
    ring_elements: int,
    tag_elements: int,
) -> bool:
    """Whether `fused_step_inputs` takes these shapes: one table shape for every layer,
    page tables, caps and key pages in whole 128-lane rows, whole RoPE tiles, the ring
    in whole pool rows, the tags in one token and the ring tables' rows in SMEM."""
    sizes = [tuple(t.size for t in tab) for tab in tables]
    widths = [size // n_req for size in sizes[0][1:]]
    ring_tokens, ring_rows = region_rows(pool, ring_elements, jnp.bfloat16)
    tag_tokens, _ = region_rows(pool, tag_elements, jnp.int32)
    rows_avail = min(n_req, nreq)
    ring_cols = sizes[0][0] // n_req
    return (
        all(size == sizes[0] for size in sizes)
        and (rows_avail * ring_cols) % LANES == 0
        and all(w % LANES == 0 for w in widths + [pages_per_seq, n_ck])
        and LANES % lp == 0
        and trig.shape[0] % TRIG_TILE == 0
        and pool.shape[-1] % LANES == 0
        and ring_rows * pool.shape[-1] == ring_elements
        and tag_tokens == 1
        and len(tables) * nreq * (sizes[0][0] // n_req) * 4 <= RING_TABLE_SMEM_BYTES
    )


def fused_step_inputs(
    pool: Any,
    tables: list[tuple[Any, Any, Any]],
    cslots: list[int],
    trig: Any,
    positions: Any,
    starts: Any,
    context: Any,
    *,
    T: int,
    nreq: int,
    pages_per_seq: int,
    n_ck: int,
    lp: int,
    physical: int,
    group: int,
    ring_elements: int,
    tag_elements: int,
    writer_pages: bool = False,
) -> dict[str, Any]:
    """`{name: array}`: `mtab [layers, nreq, pages_per_seq]`, `cktab [layers, nreq,
    n_ck]` (column c's kernel pages `comp * physical + cslot * lp + j`), `ring
    [layers * nreq, ring_elements // 128, 128]` (zeros where the context is empty),
    `ring_tags [layers * nreq, tag_elements]`, `nvis` / `tail` `[nreq * T]`,
    `ctx [nreq]`,
    `rope_rows` (`trig` at the positions, then at each request's group start) as BF16
    and `rope` as F32. Tables: `tables[o]` = layer o's flat `(ring, main, compressed)`.
    `writer_pages`: also `writer_pages [3, layers, nreq]` (`writer_page_lookups`).
    """
    assert fused_inputs_supported(
        pool,
        tables,
        trig,
        len(context),
        nreq=nreq,
        pages_per_seq=pages_per_seq,
        n_ck=n_ck,
        lp=lp,
        ring_elements=ring_elements,
        tag_elements=tag_elements,
    )
    L, M, n_req, Bq = len(tables), nreq * T, len(context), len(positions)
    rows_avail = min(n_req, nreq)
    ring_cols = tables[0][0].size // n_req
    main_w, comp_w = (t.size // n_req // LANES for t in tables[0][1:])
    ring_tokens, ring_rows = region_rows(pool, ring_elements, jnp.bfloat16)
    lane_rows = pool.shape[-1] // LANES  # ring rows as [.., 128] lanes
    block_rows = pool.shape[1]
    n_out = 9 + writer_pages
    n_rope = M + nreq
    count = L * nreq

    def kernel(pos_ref, starts_ref, ctx_ref, pool_ref, trig_ref, *refs):
        ring_t, main_t, comp_t = refs[:L], refs[L : 2 * L], refs[2 * L : 3 * L]
        outs, scratch = refs[3 * L : 3 * L + n_out], refs[3 * L + n_out :]
        (
            ck_out,
            mt_out,
            ring_out,
            rope_out,
            rows_out,
            tags_out,
            nvis_out,
            tail_out,
            ctx_out,
            *pages_out,
        ) = outs
        ids_s, main_v, comp_v, stage, trig_v, ck_v, mt_v, ring_v, sems = scratch

        def ring_tab_copy(o):
            n = rows_avail * ring_cols
            return pltpu.make_async_copy(
                ring_t[o].at[pl.ds(0, n)],
                ids_s.at[pl.ds(o * nreq * ring_cols, n)],
                sems.at[_RING_TABS],
            )

        def table_copies(o):
            return [
                pltpu.make_async_copy(
                    src[o].at[pl.ds(0, rows_avail * w)],
                    dst.at[pl.ds(o * nreq * w, rows_avail * w)],
                    sems.at[_TABLES],
                )
                for src, dst, w in ((main_t, main_v, main_w), (comp_t, comp_v, comp_w))
            ]

        # Each request's context and liveness, read once (rows past `starts`: padding).
        ctx = [ctx_ref[q] if q < n_req else jnp.int32(0) for q in range(nreq)]
        live = [
            starts_ref[q + 1] - starts_ref[q] > 0 if q < len(starts) - 1 else False
            for q in range(nreq)
        ]

        def trig_row(i):  # jnp indexing: negative indices wrap, then the gather clamps
            i = jnp.where(i < 0, i + trig.shape[0], i)
            return jnp.clip(i, 0, trig.shape[0] - 1)

        def rope_row(r):
            if r < M:
                return trig_row(pos_ref[r] if r < Bq else jnp.int32(0))
            c = ctx[r - M]
            return trig_row(
                jnp.maximum(c + (group - 1 - c % group) % group - (group - 1), 0)
            )

        def trig_copy(
            r,
        ):  # the tile-aligned rows around row r's: DMAs slice whole tiles
            first = pl.multiple_of(rope_row(r) // TRIG_TILE * TRIG_TILE, TRIG_TILE)
            return pltpu.make_async_copy(
                trig_ref.at[pl.ds(first, TRIG_TILE)], trig_v.at[r], sems.at[_TRIG]
            )

        def ring_copy(
            k, page=None
        ):  # slot `count`: the null page, read once for idle rows
            src = pool_ref.at[0 if page is None else page, pl.ds(0, ring_tokens + 1)]
            return pltpu.make_async_copy(src, stage.at[k], sems.at[_RING])

        def when_live(q, fn):  # DMAs of idle requests' rows would all read page 0
            if q < len(starts) - 1:
                pl.when(live[q])(fn)

        for o in range(L):
            ring_tab_copy(o).start()
        for o in range(L):
            for c in table_copies(o):
                c.start()
        for r in range(n_rope):
            trig_copy(r).start()

        for q in range(nreq):
            ctx_out[q] = ctx[q]
            for t in range(T):
                n = jnp.where(live[q], ctx[q] + t + 1, 0)
                nvis_out[q * T + t] = n // group
                tail_out[q * T + t] = n % group

        for o in range(L):
            ring_tab_copy(o).wait()
        ring_copy(count).start()
        for o in range(L):
            for q in range(rows_avail):
                page = jnp.maximum(ids_s[(o * nreq + q) * ring_cols], 0)
                when_live(
                    q, lambda k=o * nreq + q, page=page: ring_copy(k, page).start()
                )

        for o in range(L):
            for c in table_copies(o):
                c.wait()
        # Every layer's rows at once, row = layer * nreq + request: fewer, fuller vregs.
        row = jax.lax.broadcasted_iota(jnp.int32, (count, LANES), 0)
        lane = jax.lax.broadcasted_iota(jnp.int32, (count, LANES), 1)

        def block(src, w, b):  # column block b of every layer's [nreq, w * 128] table
            if b >= w:
                return jnp.zeros((count, LANES), jnp.int32)
            x = src[pl.ds(b, count, stride=w), :]
            return x if rows_avail == nreq else jnp.where(row % nreq < rows_avail, x, 0)

        def store(dst, b, x):
            for o in range(L):
                dst[o, :, pl.ds(b * LANES, LANES)] = x[o * nreq : (o + 1) * nreq]

        if writer_pages:
            # `writer_page_lookups` from the tables in VMEM: per row (layer, request) a
            # one-hot sum over the column blocks (one nonzero term).
            c = jnp.zeros((count, LANES), jnp.int32)
            for q in range(nreq):
                c = jnp.where(row % nreq == q, ctx[q], c)

            def lookup(src, w, col):
                col = jnp.minimum(col, w * LANES - 1)
                acc = jnp.zeros((count, 1), jnp.int32)
                for b in range(w):
                    x = jnp.where(lane + b * LANES == col, block(src, w, b), 0)
                    acc += jnp.sum(x, 1, keepdims=True)
                return acc

            col, last = c // block_rows, c - c % group + group - 1
            pages_out[0][0] = lookup(main_v, main_w, col)
            pages_out[0][1] = lookup(main_v, main_w, col + 1)
            pages_out[0][2] = lookup(comp_v, comp_w, last // block_rows)
        for b in range(pages_per_seq // LANES):
            store(mt_v, b, block(main_v, main_w, b))
        first = lane % lp
        for o, cslot in enumerate(cslots):
            if cslot:
                first = jnp.where(row // nreq == o, cslot * lp + lane % lp, first)
        for b in range(n_ck // LANES):  # output lane i: column (128 b + i) // lp
            idx = (b % lp) * (LANES // lp) + lane // lp
            x = jnp.take_along_axis(
                block(comp_v, comp_w, b // lp), idx, axis=1, mode="promise_in_bounds"
            )
            store(ck_v, b, x * physical + first)
        outs = [
            pltpu.make_async_copy(ck_v, ck_out, sems.at[_OUT]),
            pltpu.make_async_copy(mt_v, mt_out, sems.at[_OUT]),
        ]
        for c in outs:
            c.start()

        for r in range(n_rope):
            trig_copy(r).wait()
        for r in range(n_rope):  # a sublane rotation, so the BF16 bits move unchanged
            shift = (TRIG_TILE - rope_row(r) % TRIG_TILE) % TRIG_TILE
            x = pltpu.roll(trig_v[r], shift, 0)[:1]
            rope_out[pl.ds(r, 1), :] = x.astype(jnp.float32)
            if r < M:
                rows_out[pl.ds(r, 1), :] = x

        ring_copy(count).wait()
        for k in range(count):
            if k % nreq < rows_avail:
                when_live(k % nreq, lambda k=k: ring_copy(k).wait())
        for k in range(count):
            q = k % nreq
            slot = jnp.where(live[q], k, count) if q < rows_avail else count
            x = typed_ldst.load_typed(
                stage.at[slot, pl.ds(0, ring_tokens)], view_dtype=jnp.bfloat16
            ).reshape(-1, LANES)
            ring_v[k] = jnp.where(ctx[q] > 0, x, jnp.zeros_like(x))
            tags = typed_ldst.load_typed(
                stage.at[slot, pl.ds(ring_tokens, 1)], view_dtype=jnp.int32
            )
            tags_out[pl.ds(k, 1), :] = tags[:, :tag_elements]
        outs.append(pltpu.make_async_copy(ring_v, ring_out, sems.at[_OUT]))
        outs[-1].start()
        for c in outs:
            c.wait()

    # Operands the kernel reads or writes by DMA are pinned to HBM: XLA otherwise may
    # hand it small ones in VMEM, which an HBM-addressed DMA cannot read.
    hbm, vmem, smem = (
        pl.BlockSpec(memory_space=s) for s in (pltpu.HBM, pltpu.VMEM, pltpu.SMEM)
    )
    i32 = jnp.int32
    ring_shape = (count, ring_rows * lane_rows, LANES)
    out_shape = (
        pltpu.HBM((L, nreq, n_ck), i32),
        pltpu.HBM((L, nreq, pages_per_seq), i32),
        pltpu.HBM(ring_shape, jnp.bfloat16),
        jax.ShapeDtypeStruct((n_rope, trig.shape[1]), jnp.float32),
        jax.ShapeDtypeStruct((M, trig.shape[1]), trig.dtype),
        jax.ShapeDtypeStruct((count, tag_elements), i32),
        jax.ShapeDtypeStruct((M,), i32),
        jax.ShapeDtypeStruct((M,), i32),
        jax.ShapeDtypeStruct((nreq,), i32),
    ) + ((jax.ShapeDtypeStruct((3, count, 1), i32),) if writer_pages else ())
    flat = [pool, trig] + [t[0].astype(i32) for t in tables]
    flat += [t[i].astype(i32).reshape(-1, LANES) for i in (1, 2) for t in tables]
    cktab, mtab, ring, rope, rope_rows, tags, nvis, tail, ctx, *pages = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(),
            in_specs=[hbm] * len(flat),
            out_specs=[hbm] * 3 + [vmem] * 3 + [smem] * 3 + [vmem] * writer_pages,
            scratch_shapes=[
                pltpu.SMEM((L * nreq * ring_cols,), i32),
                pltpu.VMEM((count * main_w, LANES), i32),
                pltpu.VMEM((count * comp_w, LANES), i32),
                pltpu.VMEM((count + 1, ring_tokens + 1, *pool.shape[2:]), pool.dtype),
                pltpu.VMEM((n_rope, TRIG_TILE, trig.shape[1]), trig.dtype),
                pltpu.VMEM((L, nreq, n_ck), i32),
                pltpu.VMEM((L, nreq, pages_per_seq), i32),
                pltpu.VMEM(ring_shape, jnp.bfloat16),
                pltpu.SemaphoreType.DMA((5,)),
            ],
        ),
        out_shape=out_shape,
        name="qwen38_wholestep_qsa_inputs",
    )(
        positions.astype(i32),
        starts.astype(i32),
        context.astype(i32),
        *(pltpu.with_memory_space_constraint(x, pltpu.HBM) for x in flat),
    )
    return {
        "cktab": cktab,
        "mtab": mtab,
        "rope": rope,
        "rope_rows": rope_rows,
        "ring": ring,
        "ring_tags": tags,
        "nvis": nvis,
        "tail": tail,
        "ctx": ctx,
        **({"writer_pages": pages[0].reshape(3, L, nreq)} if writer_pages else {}),
    }
