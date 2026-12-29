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
"""One Pallas kernel that unpacks XLA-layout Raiden staging rows.

An XLA staging row is `(row_bytes // 128, 128)` int8: the KV pages of one
block, back to back in their row-major byte order (`make_pack_fn`). In HBM an
int8 array is tiled `(32, 128)` with four rows packed per 32-bit word, so the
row read as uint32 words is `(row_bytes // 512, 128)`: word `(s, l)` holds
byte rows `4s .. 4s + 3` of lane `l`. Each KV page, read as words in its own
tiled layout, is one of three kinds:

- "word": a 1-byte `[..., 4, 128]` page (tiled `(4, 128)`). Its words are the
  staging words as they are, so one DMA copies it from staging to the page.
- "xpose": a 1-byte `[..., 4, 128 * k]` page, `k % 8 == 0`. Word `(r, c, l)`
  takes byte `c % 4` of the 4 staging words `r * k + c // 4 + (k // 4) * b`
  (`b` = 0..3): a 4 x 4 byte transpose per group of 4 words, in VMEM.
- "lane": a 32-bit `[S, 128]` page. Word `(a, 32 q + m)` takes byte `q` of the
  staging words `(a, 4 m + j)` (`j` = 0..3): a lane transpose, in VMEM.

The kernel reads only the staging rows of its pairs (the XLA unpack relays out
the whole staging buffer before its gather) and writes only the destination
pages, with the KV arrays aliased in place. Pad pairs (`pad_pairs` repeats
pair 0) are skipped. The result is the XLA unpack's, byte for byte: every byte
is moved as an integer, never converted.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

WORD_ROW_BYTES = 512  # one row of 128 uint32 words
# Heights of a 32-bit page that tile one 128-row lane transpose.
_LANE_HEIGHTS = (8, 16, 32, 64, 128)


class _PoolGeometryLike(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def itemsize(self) -> int: ...

    def split(self, num_blocks: int) -> int: ...


class _StagingLayoutLike(Protocol):
    @property
    def num_blocks(self) -> int: ...

    @property
    def pools(self) -> Sequence[_PoolGeometryLike]: ...

    @property
    def offsets(self) -> tuple[int, ...]: ...

    @property
    def row_bytes(self) -> int: ...

    @property
    def dma(self) -> bool: ...

    @property
    def slot_pools(self) -> tuple[int, ...]: ...

    def pool_blocks(self, index: int) -> int: ...


@dataclass(frozen=True)
class FusedPage:
    """One KV array's page: `kind`, its first staging word row, and its
    `words` rows of 128 words (`k`: the lane tiles of an "xpose" page)."""

    pool: int
    kind: str
    word: int
    words: int
    k: int = 1


def fused_page_form(
    geom: _PoolGeometryLike, num_blocks: int
) -> tuple[str, int, int] | None:
    """(kind, word rows, k) of one array's page; None without a fused form."""
    if geom.split(num_blocks) != 1:
        return None
    rest = tuple(geom.shape[1:])
    if geom.itemsize == 1 and len(rest) >= 2 and rest[-2] == 4 and rest[-1] % 128 == 0:
        k = rest[-1] // 128
        groups = math.prod(rest[:-2])
        if k == 1:
            return "word", groups, 1
        if k % 8 == 0:
            return "xpose", groups * k, k
        return None
    if (
        geom.itemsize == 4
        and len(rest) == 2
        and rest[1] == 128
        and rest[0] in _LANE_HEIGHTS
    ):
        return "lane", rest[0], 1
    return None


def plan_fused_unpack(layout: _StagingLayoutLike) -> tuple[FusedPage, ...] | None:
    """Every array's page in the fused form; None (use the XLA unpack) when
    the layout is the DMA one, some array has no fused form, a page does not
    start on a word row, or the 32-bit pages differ in height."""
    row_split = int(getattr(layout, "row_split", 1))
    if (
        layout.dma
        or row_split <= 0
        or layout.row_bytes % (row_split * WORD_ROW_BYTES)
    ):
        return None
    out = []
    for i, (geom, off) in enumerate(zip(layout.pools, layout.offsets)):
        form = fused_page_form(geom, layout.pool_blocks(i))
        if form is None or off % WORD_ROW_BYTES:
            return None
        kind, words, k = form
        out.append(FusedPage(i, kind, off // WORD_ROW_BYTES, words, k))
    if len({p.words for p in out if p.kind == "lane"}) > 1:
        return None
    if len({(p.words, p.k) for p in out if p.kind == "xpose"}) > 1:
        return None
    return tuple(out)


def _byte_transpose4(x):
    """Per group of 4 rows (`b`) of uint32 words: byte `j` of row `b` ->
    byte `b` of row `j`, lane-wise (two butterfly steps)."""
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    n = x.shape[0]
    sub = jnp.arange(n, dtype=jnp.int32)[:, None]
    sub = jnp.broadcast_to(sub, x.shape)
    lo = (sub & 2) == 0
    p = jnp.where(lo, pltpu.roll(x, n - 2, 0), pltpu.roll(x, 2, 0))
    y = jnp.where(
        lo,
        (x & jnp.uint32(0x0000FFFF)) | (p << 16),
        (p >> 16) | (x & jnp.uint32(0xFFFF0000)),
    )
    lo = (sub & 1) == 0
    q = jnp.where(lo, pltpu.roll(y, n - 1, 0), pltpu.roll(y, 1, 0))
    m = jnp.uint32(0x00FF00FF)
    return jnp.where(
        lo,
        (y & m) | ((q & m) << 8),
        ((q >> 8) & m) | (y & jnp.uint32(0xFF00FF00)),
    )


def _xpose_deinterleave_xk8(x, m_r4_1, m_r4_2, m_r8_lo, m_r8_hi):
    """For xk == 8 (g == 2), permutes every 8-row group
    `[a0, b0, a1, b1, a2, b2, a3, b3]` -> `[a0, a1, a2, a3, b0, b1, b2, b3]`
    across the full `(xw, 128)` tile in two vectorized sublane rolls."""
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    xw = x.shape[0]
    s1 = jnp.where(
        m_r4_1,
        pltpu.roll(x, xw - 1, 0),
        jnp.where(m_r4_2, pltpu.roll(x, 1, 0), x),
    )
    return jnp.where(
        m_r8_lo,
        pltpu.roll(s1, xw - 2, 0),
        jnp.where(m_r8_hi, pltpu.roll(s1, 2, 0), s1),
    )


def make_fused_unpack(
    layout: _StagingLayoutLike, interpret: bool = False
) -> Callable | None:
    """`(pools, staging, rows, blocks) -> pools'` as one Pallas kernel, or
    None when the layout has no fused form (`plan_fused_unpack`)."""
    plan = plan_fused_unpack(layout)
    if plan is None:
        return None
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    num_pools = len(layout.pools)
    row_split = int(getattr(layout, "row_split", 1))
    block_words = (layout.row_bytes // row_split) // WORD_ROW_BYTES
    # Route ALL word pages through VMEM rather than HBM->HBM direct DMAs:
    # on TPU v7x Ghostfish, HBM->HBM direct DMA runs at ~64 GB/s (~1.7% HBM
    # roofline), whereas VMEM-staged HBM->VMEM->HBM runs at full ~2-3 TB/s.
    word_pages = [p for p in plan if p.kind == "word"]
    word_offsets: list[tuple[FusedPage, int, int]] = []
    w_total_rows = 0
    for p in word_pages:
        pw_pad = ((p.words + 7) // 8) * 8
        word_offsets.append((p, w_total_rows, pw_pad))
        w_total_rows += pw_pad
    xpose_pages = [p for p in plan if p.kind == "xpose"]
    lane_pages = [p for p in plan if p.kind == "lane"]
    xw = xpose_pages[0].words if xpose_pages else 8
    xk = xpose_pages[0].k if xpose_pages else 8
    lw = lane_pages[0].words if lane_pages else 8
    n_x = max(len(xpose_pages), 1)
    # Lane pages run in batches of 128 word rows; pad to whole batches.
    per_batch = 128 // lw
    n_lb = max(-(-len(lane_pages) // per_batch), 1)
    n_l = n_lb * per_batch
    u32 = jnp.uint32

    def _copy_segments(stg, row, p: FusedPage, dst_ref, sem):
        if row_split == 1:
            return [
                pltpu.make_async_copy(
                    stg.at[row, pl.ds(p.word, p.words)], dst_ref, sem
                )
            ]
        copies = []
        rem = p.words
        w = p.word
        dst_off = 0
        while rem > 0:
            seg = w // block_words
            sub = w % block_words
            take = min(rem, block_words - sub)
            src_slice = stg.at[row * row_split + seg, pl.ds(sub, take)]
            dst_slice = (
                dst_ref
                if dst_off == 0 and take == p.words
                else dst_ref.at[pl.ds(dst_off, take)]
            )
            copies.append(pltpu.make_async_copy(src_slice, dst_slice, sem))
            w += take
            dst_off += take
            rem -= take
        return copies

    def views(pools_out, staging):
        # row_split == 1: (rows, row_bytes // 512, 128)
        # row_split >  1: (staging_blocks, block_words, 128)
        stg = staging.bitcast(u32)
        out = []
        for p in plan:
            ref = pools_out[p.pool]
            if ref.dtype.itemsize == 4:
                if ref.dtype != u32:
                    ref = ref.bitcast(u32)
            else:
                ref = ref.bitcast(u32).reshape(ref.shape[0], p.words, 128)
            out.append(ref)
        return stg, out

    def _run_vpu(xin_s, xout_s, lin_s, lout_s, tbuf, wbuf_in_s, wbuf_out_s, masks):
        if word_offsets and wbuf_out_s is not None:
            # Copy the entire flat VMEM word buffer in large 256-row VPU chunks
            # so DMA_out(i-1) from wbuf_out[nxt] never races with DMA_in(i+1)
            # into wbuf_in[nxt].
            chunk = 256
            for off in range(0, w_total_rows, chunk):
                take = min(chunk, w_total_rows - off)
                wbuf_out_s[pl.ds(off, take), :] = wbuf_in_s[pl.ds(off, take), :]

        if xpose_pages:
            if xk == 8:
                m_r4_1, m_r4_2, m_r8_lo, m_r8_hi = masks

                @pl.loop(0, len(xpose_pages))
                def _(j):
                    s2 = _xpose_deinterleave_xk8(
                        xin_s[j], m_r4_1, m_r4_2, m_r8_lo, m_r8_hi
                    )
                    xout_s[j] = _byte_transpose4(s2)

            else:

                @pl.loop(0, len(xpose_pages))
                def _(j):
                    g = xk // 4
                    for r in range(xw // xk):
                        base = r * xk
                        parts = [
                            xin_s[j, pl.ds(base + h, 4, stride=g), :]
                            for h in range(g)
                        ]
                        x = parts[0] if g == 1 else jnp.concatenate(parts, axis=0)
                        xout_s[j, pl.ds(base, xk), :] = _byte_transpose4(x)

        if lane_pages:

            @pl.loop(0, n_lb)
            def _(t):
                m = lin_s[pl.ds(t * per_batch, per_batch)].reshape(
                    per_batch * lw, 128
                )
                tbuf[...] = m.T  # row: lane 4 * mm + jj, column: page word row
                parts = []
                for q in range(4):
                    acc = None
                    for jj in range(4):
                        v = tbuf[pl.ds(jj, 32, stride=4), :]
                        v = ((v >> (8 * q)) & u32(0xFF)) << (8 * jj)
                        acc = v if acc is None else acc | v
                    parts.append(acc)
                o = jnp.concatenate(parts, axis=0).T
                lout_s[pl.ds(t * per_batch, per_batch)] = o.reshape(
                    per_batch, lw, 128
                )

    def _xk8_masks():
        if not xpose_pages or xk != 8:
            return None
        sub = jnp.broadcast_to(jnp.arange(xw, dtype=jnp.int32)[:, None], (xw, 128))
        r4 = sub & 3
        r8 = sub & 7
        return (
            r4 == 1,
            r4 == 2,
            jnp.logical_or(r8 == 2, r8 == 3),
            jnp.logical_or(r8 == 4, r8 == 5),
        )

    def _single_slot_kernel(rows_ref, blocks_ref, staging, *refs):
        pools_out = refs[num_pools : 2 * num_pools]
        if word_offsets:
            xin, xout, lin, lout, tbuf, wbuf, sem_in, sem_out = refs[
                2 * num_pools :
            ]
        else:
            xin, xout, lin, lout, tbuf, sem_in, sem_out = refs[2 * num_pools :]
            wbuf = None
        i = pl.program_id(0)
        row, blk = rows_ref[i], blocks_ref[i]
        stg, dst = views(pools_out, staging)
        valid = jnp.logical_or(i == 0, blk != blocks_ref[0])
        masks = _xk8_masks()

        @pl.when(valid)
        def _():
            ins = []
            for p, w_off, _ in word_offsets:
                ins.extend(
                    _copy_segments(
                        stg, row, p, wbuf.at[pl.ds(w_off, p.words)], sem_in
                    )
                )
            for j, p in enumerate(xpose_pages):
                ins.extend(_copy_segments(stg, row, p, xin.at[j], sem_in))
            for j, p in enumerate(lane_pages):
                ins.extend(_copy_segments(stg, row, p, lin.at[j], sem_in))
            for c in ins:
                c.start()
            for c in ins:
                c.wait()

            _run_vpu(xin, xout, lin, lout, tbuf, wbuf, None, masks)

            outs = (
                [
                    pltpu.make_async_copy(
                        wbuf.at[pl.ds(w_off, p.words)],
                        dst[p.pool].at[blk],
                        sem_out,
                    )
                    for p, w_off, _ in word_offsets
                ]
                + [
                    pltpu.make_async_copy(xout.at[j], dst[p.pool].at[blk], sem_out)
                    for j, p in enumerate(xpose_pages)
                ]
                + [
                    pltpu.make_async_copy(lout.at[j], dst[p.pool].at[blk], sem_out)
                    for j, p in enumerate(lane_pages)
                ]
            )
            for c in outs:
                c.start()
            for c in outs:
                c.wait()

    def _make_pipelined_kernel(n: int):
        def pipelined_kernel(rows_ref, blocks_ref, staging, *refs):
            pools_out = refs[num_pools : 2 * num_pools]
            if word_offsets:
                (
                    xin,
                    xout,
                    lin,
                    lout,
                    tbuf,
                    wbuf_in,
                    wbuf_out,
                    sem_in,
                    sem_out,
                ) = refs[2 * num_pools :]
            else:
                xin, xout, lin, lout, tbuf, sem_in, sem_out = refs[
                    2 * num_pools :
                ]
                wbuf_in = None
                wbuf_out = None
            stg, dst = views(pools_out, staging)
            blk0 = blocks_ref[0]
            masks = _xk8_masks()

            def _is_valid(idx):
                in_bounds = jnp.logical_and(idx >= 0, idx < n)
                safe = jnp.clip(idx, 0, n - 1)
                return jnp.logical_and(
                    in_bounds,
                    jnp.logical_or(idx == 0, blocks_ref[safe] != blk0),
                )

            def _ins_copies(row, slot):
                sem = sem_in.at[slot]
                copies = []
                for p, w_off, _ in word_offsets:
                    copies.extend(
                        _copy_segments(
                            stg, row, p, wbuf_in.at[slot, pl.ds(w_off, p.words)], sem
                        )
                    )
                for j, p in enumerate(xpose_pages):
                    copies.extend(_copy_segments(stg, row, p, xin.at[slot, j], sem))
                for j, p in enumerate(lane_pages):
                    copies.extend(_copy_segments(stg, row, p, lin.at[slot, j], sem))
                return copies

            def _outs_copies(blk, slot):
                sem = sem_out.at[slot]
                copies = [
                    pltpu.make_async_copy(
                        wbuf_out.at[slot, pl.ds(w_off, p.words)],
                        dst[p.pool].at[blk],
                        sem,
                    )
                    for p, w_off, _ in word_offsets
                ]
                copies += [
                    pltpu.make_async_copy(
                        xout.at[slot, j], dst[p.pool].at[blk], sem
                    )
                    for j, p in enumerate(xpose_pages)
                ]
                copies += [
                    pltpu.make_async_copy(
                        lout.at[slot, j], dst[p.pool].at[blk], sem
                    )
                    for j, p in enumerate(lane_pages)
                ]
                return copies

            # Prologue: start DMA_in(0) into slot 0.
            r0 = rows_ref[0]
            for c in _ins_copies(r0, 0):
                c.start()

            @pl.loop(0, n)
            def _(i):
                s = i & 1
                nxt = (i + 1) & 1

                # Prefetch i + 1 into slot nxt while VPU runs on slot s.
                @pl.when(_is_valid(i + 1))
                def _():
                    safe_nxt = jnp.minimum(i + 1, n - 1)
                    rn = rows_ref[safe_nxt]
                    for c in _ins_copies(rn, nxt):
                        c.start()

                # Retire DMA_out(i - 2) on slot s regardless of is_valid(i) so
                # no started DMA_out is ever leaked past padded tail pairs.
                @pl.when(_is_valid(i - 2))
                def _():
                    safe_p2 = jnp.maximum(i - 2, 0)
                    bp2 = blocks_ref[safe_p2]
                    for c in _outs_copies(bp2, s):
                        c.wait()

                @pl.when(_is_valid(i))
                def _():
                    ri, bi = rows_ref[i], blocks_ref[i]
                    for c in _ins_copies(ri, s):
                        c.wait()
                    _run_vpu(
                        xin.at[s],
                        xout.at[s],
                        lin.at[s],
                        lout.at[s],
                        tbuf,
                        None if wbuf_in is None else wbuf_in.at[s],
                        None if wbuf_out is None else wbuf_out.at[s],
                        masks,
                    )
                    for c in _outs_copies(bi, s):
                        c.start()

            # Epilogue: retire the last <= 2 in-flight DMA_out waves.
            for tail_idx in (n - 2, n - 1):

                @pl.when(_is_valid(tail_idx))
                def _():
                    safe_t = max(tail_idx, 0)
                    for c in _outs_copies(blocks_ref[safe_t], tail_idx & 1):
                        c.wait()

        return pipelined_kernel

    single_vmem = 4 * (
        2 * n_x * xw * 128 + 2 * n_l * lw * 128 + 128 * per_batch * lw
    )
    if word_offsets:
        single_vmem += 4 * w_total_rows * 128

    single_scratch = [
        pltpu.VMEM((n_x, xw, 128), u32),
        pltpu.VMEM((n_x, xw, 128), u32),
        pltpu.VMEM((n_l, lw, 128), u32),
        pltpu.VMEM((n_l, lw, 128), u32),
        pltpu.VMEM((128, per_batch * lw), u32),
    ]
    if word_offsets:
        single_scratch.append(pltpu.VMEM((w_total_rows, 128), u32))
    single_scratch.extend([pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA])

    pipe_vmem = 4 * (
        4 * n_x * xw * 128 + 4 * n_l * lw * 128 + 128 * per_batch * lw
    )
    if word_offsets:
        pipe_vmem += 4 * 4 * w_total_rows * 128
    can_pipeline = pipe_vmem <= (36 << 20)

    pipe_scratch = [
        pltpu.VMEM((2, n_x, xw, 128), u32),
        pltpu.VMEM((2, n_x, xw, 128), u32),
        pltpu.VMEM((2, n_l, lw, 128), u32),
        pltpu.VMEM((2, n_l, lw, 128), u32),
        pltpu.VMEM((128, per_batch * lw), u32),
    ]
    if word_offsets:
        pipe_scratch.append(pltpu.VMEM((2, w_total_rows, 128), u32))
        pipe_scratch.append(pltpu.VMEM((2, w_total_rows, 128), u32))
    pipe_scratch.extend(
        [
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((2,)),
        ]
    )

    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    single_params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=single_vmem + (16 << 20),
    )
    pipe_params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=pipe_vmem + (16 << 20),
    )

    def unpack(pools, staging, rows, blocks):
        n = rows.shape[0]
        use_pipe = can_pipeline and n >= 2
        return list(
            pl.pallas_call(
                _make_pipelined_kernel(n) if use_pipe else _single_slot_kernel,
                out_shape=[jax.ShapeDtypeStruct(p.shape, p.dtype) for p in pools],
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=2,
                    grid=(1,) if use_pipe else (n,),
                    in_specs=[any_spec] * (num_pools + 1),
                    out_specs=[any_spec] * num_pools,
                    scratch_shapes=pipe_scratch if use_pipe else single_scratch,
                ),
                input_output_aliases={3 + k: k for k in range(num_pools)},
                compiler_params=pipe_params if use_pipe else single_params,
                interpret=interpret,
            )(rows, blocks, staging, *pools)
        )

    return unpack
