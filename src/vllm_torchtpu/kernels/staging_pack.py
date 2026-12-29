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
"""One Pallas kernel that packs XLA-layout Raiden staging rows.

The inverse of `staging_unpack`: the same page kinds (`plan_fused_unpack`),
each page read in its own tiled layout as uint32 words and written to its
staging words, with the staging buffer aliased in place:

- "word": copied as it is.
- "xpose" (`k == 8`): the 4 x 4 byte transpose per group of 4 words (its own
  inverse), then each 8-word group interleaved back to staging order.
- "lane": staging word `(a, 4 m + j)` takes byte `j` of the page words
  `(a, 32 q + m)` (`q` = 0..3) as its byte `q`: a lane transpose, in VMEM.

The XLA pack (`make_pack_fn`) gathers every page, concatenates the rows and
scatters them into the whole staging buffer, with a relayout of each
step; this kernel reads only the pages of its pairs and writes only their
staging rows, the row's pad bytes zeroed. Pad pairs (`pad_pairs` repeats
pair 0) are skipped. The pages of slot-indexed arrays (`slot_pools`,
pp_draft_kv_window side caches) are read at the pair's slot, as in the XLA
pack. The rows are the XLA pack's, byte for byte: every byte is moved as an
integer.
"""

from __future__ import annotations

from collections.abc import Callable

from vllm_torchtpu.kernels.staging_unpack import (
    WORD_ROW_BYTES,
    FusedPage,
    _byte_transpose4,
    _StagingLayoutLike,
    plan_fused_unpack,
)


def plan_fused_pack(layout: _StagingLayoutLike) -> tuple[FusedPage, ...] | None:
    """The pages of `plan_fused_unpack`; None (use the XLA pack) also when
    rows are split or an "xpose" page is not 8 lane tiles wide."""
    plan = plan_fused_unpack(layout)
    if (
        plan is None
        or int(getattr(layout, "row_split", 1)) != 1
        or any(p.kind == "xpose" and p.k != 8 for p in plan)
    ):
        return None
    return plan


def _interleave_xk8(x, m_r4_1, m_r4_2, m_r8_lo, m_r8_hi):
    """Every 8-row group `[a0, a1, a2, a3, b0, b1, b2, b3]` ->
    `[a0, b0, a1, b1, a2, b2, a3, b3]`: `staging_unpack`'s deinterleave (two
    row swaps, each its own inverse) in reverse order."""
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    xw = x.shape[0]
    s1 = jnp.where(
        m_r8_lo,
        pltpu.roll(x, xw - 2, 0),
        jnp.where(m_r8_hi, pltpu.roll(x, 2, 0), x),
    )
    return jnp.where(
        m_r4_1,
        pltpu.roll(s1, xw - 1, 0),
        jnp.where(m_r4_2, pltpu.roll(s1, 1, 0), s1),
    )


def _pad_words(layout: _StagingLayoutLike, plan) -> tuple[int, int]:
    """(first word row, word rows) of the row's pad past its last page."""
    first = max(p.word + p.words for p in plan)
    return first, layout.row_bytes // WORD_ROW_BYTES - first


def _lane_plane(t, j: int):
    """Staging words `4 m + j` (`m` = 0..31) of a lane batch from its
    transposed page words `t` (row: page lane `32 q + m`): byte `j` of page
    lane `32 q + m` as byte `q`."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl

    acc = None
    for q in range(4):
        v = t[pl.ds(32 * q, 32), :]
        v = ((v >> (8 * j)) & jnp.uint32(0xFF)) << (8 * q)
        acc = v if acc is None else acc | v
    return acc


def make_fused_pack(
    layout: _StagingLayoutLike, interpret: bool = False
) -> Callable | None:
    """`(staging, pools, blocks, rows[, slots]) -> staging'` as one Pallas
    kernel (`slots` for `layout.slot_pools`, as `make_pack_fn`), or None when
    the layout has no fused form (`plan_fused_pack`). Every block and slot
    must be in range: a page is read by DMA, which the XLA gather's clamping
    does not cover."""
    plan = plan_fused_pack(layout)
    if plan is None:
        return None
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    num_pools = len(layout.pools)
    slot_pools = frozenset(layout.slot_pools)
    num_prefetch = 3 if slot_pools else 2
    word_pages = [p for p in plan if p.kind == "word"]
    word_offsets: list[tuple[FusedPage, int]] = []
    w_total_rows = 0
    for p in word_pages:
        word_offsets.append((p, w_total_rows))
        w_total_rows += -(-p.words // 8) * 8
    w_total_rows = max(w_total_rows, 8)
    xpose_pages = [p for p in plan if p.kind == "xpose"]
    lane_pages = [p for p in plan if p.kind == "lane"]
    xw = xpose_pages[0].words if xpose_pages else 8
    lw = lane_pages[0].words if lane_pages else 8
    n_x = max(len(xpose_pages), 1)
    # Lane pages run in batches of 128 word rows; pad to whole batches.
    per_batch = 128 // lw
    n_lb = max(-(-len(lane_pages) // per_batch), 1)
    n_l = n_lb * per_batch
    # The row's pad words past the last page (zeroed, as the XLA pack does).
    pad_word, pad_words = _pad_words(layout, plan)
    u32 = jnp.uint32

    def views(staging, pools):
        stg = staging.bitcast(u32)  # (rows, row_bytes // 512, 128)
        out = []
        for p in plan:
            ref = pools[p.pool]
            if ref.dtype.itemsize == 4:
                if ref.dtype != u32:
                    ref = ref.bitcast(u32)
            else:
                ref = ref.bitcast(u32).reshape(ref.shape[0], p.words, 128)
            out.append(ref)
        return stg, out

    def _xk8_masks():
        if not xpose_pages:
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

    def _run_vpu(xin, xout, lin, lout, tin, tout, win, wout, masks):
        if word_offsets:
            # A VPU copy keeps the next pair's page DMAs (into `win`) clear of
            # this pair's staging DMAs (out of `wout`).
            wout[...] = win[...]
        if xpose_pages:

            @pl.loop(0, len(xpose_pages))
            def _(j):
                xout[j] = _interleave_xk8(_byte_transpose4(xin[j]), *masks)

        if lane_pages:

            @pl.loop(0, n_lb)
            def _(t):
                m = lin[pl.ds(t * per_batch, per_batch)].reshape(per_batch * lw, 128)
                tin[...] = m.T  # row: page lane 32 * q + mm, column: word row
                for j in range(4):
                    tout[pl.ds(j, 32, stride=4), :] = _lane_plane(tin, j)
                lout[pl.ds(t * per_batch, per_batch)] = tout[...].T.reshape(
                    per_batch, lw, 128
                )

    def _make_kernel(n: int):
        def kernel(rows_ref, blocks_ref, *refs):
            slots_ref = None
            if slot_pools:
                slots_ref, *refs = refs
            staging, *refs = refs
            pools = refs[:num_pools]
            stg_out = refs[num_pools]
            xin, xout, lin, lout, tin, tout, win, wout, zeros = refs[
                num_pools + 1 : num_pools + 10
            ]
            sem_in, sem_out = refs[num_pools + 10 :]
            del staging  # aliased to stg_out
            stg, src = views(stg_out, pools)
            row0 = rows_ref[0]
            masks = _xk8_masks()

            def _is_valid(idx):
                in_bounds = jnp.logical_and(idx >= 0, idx < n)
                safe = jnp.clip(idx, 0, n - 1)
                return jnp.logical_and(
                    in_bounds, jnp.logical_or(idx == 0, rows_ref[safe] != row0)
                )

            def _ins(i, slot):
                blk = blocks_ref[i]
                side = slots_ref[i] if slot_pools else None

                def page(p):
                    return src[p.pool].at[side if p.pool in slot_pools else blk]

                sem = sem_in.at[slot]
                copies = [
                    pltpu.make_async_copy(
                        page(p), win.at[slot, pl.ds(w, p.words)], sem
                    )
                    for p, w in word_offsets
                ]
                copies += [
                    pltpu.make_async_copy(page(p), xin.at[slot, j], sem)
                    for j, p in enumerate(xpose_pages)
                ]
                copies += [
                    pltpu.make_async_copy(page(p), lin.at[slot, j], sem)
                    for j, p in enumerate(lane_pages)
                ]
                return copies

            def _outs(row, slot):
                sem = sem_out.at[slot]
                copies = [
                    pltpu.make_async_copy(
                        wout.at[slot, pl.ds(w, p.words)],
                        stg.at[row, pl.ds(p.word, p.words)],
                        sem,
                    )
                    for p, w in word_offsets
                ]
                copies += [
                    pltpu.make_async_copy(
                        xout.at[slot, j], stg.at[row, pl.ds(p.word, p.words)], sem
                    )
                    for j, p in enumerate(xpose_pages)
                ]
                copies += [
                    pltpu.make_async_copy(
                        lout.at[slot, j], stg.at[row, pl.ds(p.word, p.words)], sem
                    )
                    for j, p in enumerate(lane_pages)
                ]
                if pad_words:
                    copies.append(
                        pltpu.make_async_copy(
                            zeros, stg.at[row, pl.ds(pad_word, pad_words)], sem
                        )
                    )
                return copies

            if pad_words:
                zeros[...] = jnp.zeros(zeros.shape, u32)
            for c in _ins(0, 0):
                c.start()

            @pl.loop(0, n)
            def _(i):
                s = i & 1

                # Prefetch pair i + 1 into the other slot while this one runs.
                @pl.when(_is_valid(i + 1))
                def _():
                    for c in _ins(jnp.minimum(i + 1, n - 1), 1 - s):
                        c.start()

                # Retire pair i - 2's staging DMAs before slot s is rewritten.
                @pl.when(_is_valid(i - 2))
                def _():
                    for c in _outs(rows_ref[jnp.maximum(i - 2, 0)], s):
                        c.wait()

                @pl.when(_is_valid(i))
                def _():
                    for c in _ins(i, s):
                        c.wait()
                    _run_vpu(
                        xin.at[s],
                        xout.at[s],
                        lin.at[s],
                        lout.at[s],
                        tin,
                        tout,
                        win.at[s],
                        wout.at[s],
                        masks,
                    )
                    for c in _outs(rows_ref[i], s):
                        c.start()

            # Retire the last two pairs' staging DMAs.
            for tail in (n - 2, n - 1):

                @pl.when(_is_valid(tail))
                def _():
                    for c in _outs(rows_ref[max(tail, 0)], tail & 1):
                        c.wait()

        return kernel

    scratch = [
        pltpu.VMEM((2, n_x, xw, 128), u32),
        pltpu.VMEM((2, n_x, xw, 128), u32),
        pltpu.VMEM((2, n_l, lw, 128), u32),
        pltpu.VMEM((2, n_l, lw, 128), u32),
        pltpu.VMEM((128, per_batch * lw), u32),
        pltpu.VMEM((128, per_batch * lw), u32),
        pltpu.VMEM((2, w_total_rows, 128), u32),
        pltpu.VMEM((2, w_total_rows, 128), u32),
        pltpu.VMEM((max(pad_words, 1), 128), u32),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    word_rows = (
        4 * n_x * xw
        + 4 * n_l * lw
        + 2 * per_batch * lw
        + 4 * w_total_rows
        + max(pad_words, 1)
    )
    vmem = WORD_ROW_BYTES * word_rows
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    params = pltpu.CompilerParams(
        dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem + (16 << 20)
    )

    def pack(staging, pools, blocks, rows, slots=None):
        if bool(slot_pools) != (slots is not None):
            raise ValueError("a pack takes slots exactly when the layout has them")
        prefetch = (rows, blocks) + ((slots,) if slot_pools else ())
        return pl.pallas_call(
            _make_kernel(rows.shape[0]),
            out_shape=jax.ShapeDtypeStruct(staging.shape, staging.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=num_prefetch,
                grid=(1,),
                in_specs=[any_spec] * (num_pools + 1),
                out_specs=any_spec,
                scratch_shapes=scratch,
            ),
            input_output_aliases={num_prefetch: 0},
            compiler_params=params,
            interpret=interpret,
        )(*prefetch, staging, *pools)

    return pack
