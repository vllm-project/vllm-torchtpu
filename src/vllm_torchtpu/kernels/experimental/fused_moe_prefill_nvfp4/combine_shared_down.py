# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""The one-core MoE layer's output in one Pallas call: the routed combine and the
shared expert's down projection, summed.

Without it the layer ends in two calls on the TensorCore: the flat combine
(``prefill_v2.build_combine``) writes the routed sum ``m`` [T, H] to HBM, and
XLA's fusion of the shared expert's down projection (``xla_quantized_matmul``)
reads it back to add ``m * routed_scale``. Here the tokens go in tiles of
``tile_rows``. Each gather step stages ``step_tokens`` tokens' slab rows (the
flat combine's row DMAs, issued ``lead`` steps ahead) and sums them, and the
same straight-line block computes one column chunk of the previous tile's down
projection against the whole down weight, held in VMEM, plus that tile's sums.
The block is one scheduling region, so the MXU work and its epilogue issue in
the slots the gather's sums leave free; ``m`` never reaches HBM.

Bit for bit the pair it replaces: ``m`` is the combine's f32 sum in slot order
rounded to bf16; the down projection is one whole-K fp8 dot to f32 scaled by
the row and then the column scale; and the two meet as XLA's fusion of
``bf16(down) + bf16(m) * routed_scale`` computes it, in f32 with one rounding
(measured equal on a v7x: tests/kernels/test_moe_combine_shared_down.py). The
served program has that fusion: torch_tpu inlines down_proj's op, and XLA fuses
its dot, the convert and the runner's multiply and add into one kernel.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.fused_moe.v2 import host as v2_host

_LANES = 128
# Tokens one reduction body sums before its rows are relaid out token-major
# (one bf16 output tile of sublanes).
_CHUNK = 16
# The last tile's down projection runs after the gather with nothing to hide
# under, so a short tile shortens the call; each step's share of a 128-row tile
# still hides under the gather (512 -> 128 rows: 166.6 -> 160.7 us at 4096
# tokens on a v7x).
TILE_ROWS = 128
STEP_TOKENS = 64
# Row buffers in the gather ring, and how many steps ahead rows are issued.
PARITIES = 4
LEAD = 2
# Output columns per dot of the down projection: 256 measured 5% faster than
# one dot per 768-column chunk on a v7x (the smaller dots interleave better
# with the gather's sums).
_PIECE = 256


def _vmem_buffers(topk, hidden, inter, tile_rows, step_tokens):
    """(shape, dtype) of each VMEM scratch buffer, in the kernel's order."""
    per_tile = tile_rows // step_tokens
    n_chunk = hidden // per_tile
    fp8, bf16, f32 = jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32
    return (
        ((PARITIES, topk * step_tokens, hidden // _LANES, _LANES), bf16),  # rows
        ((step_tokens, hidden // _LANES, _LANES), bf16),  # a step's sums
        ((2, per_tile, tile_rows, n_chunk), bf16),  # two tiles' sums, by chunk
        ((2, tile_rows, inter), fp8),  # two tiles' shared intermediate
        ((2, tile_rows, 1), f32),  # and its row scales
        ((per_tile, inter, n_chunk), fp8),  # the down weight, by chunk
        ((per_tile, 1, n_chunk), f32),  # its column scales
        ((2, tile_rows, n_chunk), bf16),  # two output chunks
    )


def _vmem_bytes(buffers):
    """VMEM the buffers take in (8 * 4 / itemsize, 128) tiles."""
    total = 0
    for shape, dtype in buffers:
        size = jnp.dtype(dtype).itemsize
        *lead, rows, cols = shape
        sub = 8 * 4 // size
        total += (
            math.prod(lead) * -(-rows // sub) * sub * -(-cols // _LANES) * _LANES * size
        )
    return total


def unsupported_reason(
    tokens, topk, hidden, inter, *, tile_rows=TILE_ROWS, step_tokens=STEP_TOKENS
):
    """None if the kernel takes these shapes, else the reason."""
    if tokens % tile_rows or tokens < 2 * tile_rows:
        return f"tokens {tokens} is not a multiple (>= 2) of the {tile_rows}-row tile"
    if tile_rows % step_tokens or step_tokens % _CHUNK:
        return f"tile {tile_rows} / step {step_tokens} / chunk {_CHUNK} do not nest"
    if (tile_rows // step_tokens) % 2:
        # The two output buffers alternate by chunk across tile boundaries.
        return f"tile {tile_rows} is an odd number of {step_tokens}-token steps"
    if (tokens // step_tokens) % PARITIES:
        return f"tokens {tokens} is not a multiple of {step_tokens * PARITIES}"
    per_tile = tile_rows // step_tokens
    if hidden % (per_tile * _LANES):
        return f"hidden {hidden} does not split in {per_tile} lane-aligned chunks"
    if inter % _LANES or hidden % _LANES:
        return f"intermediate {inter} / hidden {hidden} not lane multiples"
    if topk < 1:
        return "topk < 1"
    need = _vmem_bytes(_vmem_buffers(topk, hidden, inter, tile_rows, step_tokens))
    # Mosaic's own temporaries beside the scratch: a dot piece's f32 result,
    # its routed term and their sum, and a reduction chunk's f32 sums and
    # their token-major relayout.
    need += 3 * tile_rows * _PIECE * 4 + 2 * _CHUNK * hidden * 4
    if need > v2_host.vmem_limit():
        return f"needs {need} B of VMEM, over the {v2_host.vmem_limit()} B budget"
    return None


@functools.cache
def build(
    *,
    tokens,
    topk,
    hidden,
    inter,
    routed_scale,
    tile_rows=TILE_ROWS,
    step_tokens=STEP_TOKENS,
    tile_order=False,
):
    """``fn(slab, coef, pos, mid_q, mid_scale, w2, w2_scale) -> bf16 [T, H]``:
    slab bf16 [R, H/128, 128] (the routed experts' rows), coef f32 [T, topk]
    and pos int32 [T, topk] (each route's weight and slab row), mid_q fp8
    [T, I] and mid_scale f32 [T, 1] (the shared expert's quantized
    intermediate), w2 fp8 [I, H] and w2_scale f32 [H]. With ``tile_order``
    coef and pos come in ``slab_rows.in_tile_order``, [T * topk / 128, 128]."""
    reason = unsupported_reason(
        tokens, topk, hidden, inter, tile_rows=tile_rows, step_tokens=step_tokens
    )
    if reason is not None:
        raise ValueError(reason)
    if tile_order and (_LANES % step_tokens or tokens % _LANES):
        raise ValueError(f"tile order needs {step_tokens}-token steps within a tile")
    bf16, f32 = jnp.bfloat16, jnp.float32
    if float(np.asarray(routed_scale, bf16)) != float(routed_scale):
        raise ValueError(f"routed_scale {routed_scale} is not exact in bf16")
    tb = step_tokens
    steps, tiles, per_tile = tokens // tb, tokens // tile_rows, tile_rows // tb
    # One output column chunk of the previous tile per gather step.
    n_chunk = hidden // per_tile
    piece = math.gcd(n_chunk, _PIECE)
    # Flat table index of route k of token r of a step: the step's base plus a
    # static offset.
    if tile_order:
        q = _LANES // tb

        def step_base(step):
            return step // q * (topk * _LANES) + step % q * tb

        def route_off(r, k):
            return k * _LANES + r
    else:

        def step_base(step):
            return step * tb * topk

        def route_off(r, k):
            return r * topk + k

    def kernel(
        pos_sm,
        coef_sm,
        slab_hbm,
        midq_hbm,
        ms_hbm,
        w2_hbm,
        ws_hbm,
        out_hbm,
        rows_vm,
        sum_vm,
        m_vm,
        midq_vm,
        ms_vm,
        w2_vm,
        ws_vm,
        out_vm,
        row_sems,
        in_sems,
        out_sems,
        w_sems,
    ):
        def start_row(route, parity, token, k):
            pltpu.make_async_copy(
                slab_hbm.at[pos_sm[route]],
                rows_vm.at[parity, k * tb + token],
                row_sems.at[parity],
            ).start(priority=k % 2)

        def rows_wait(parity):
            pltpu.make_async_copy(
                rows_vm.at[parity], rows_vm.at[parity], row_sems.at[parity]
            ).wait()

        def tile_inputs(tile):
            par = tile % 2
            rows = pl.ds(pl.multiple_of(tile * tile_rows, tile_rows), tile_rows)
            return (
                pltpu.make_async_copy(
                    midq_hbm.at[rows], midq_vm.at[par], in_sems.at[0, par]
                ),
                pltpu.make_async_copy(
                    ms_hbm.at[rows], ms_vm.at[par], in_sems.at[1, par]
                ),
            )

        def out_copy(tile, c):
            rows = pl.ds(pl.multiple_of(tile * tile_rows, tile_rows), tile_rows)
            cols = pl.ds(pl.multiple_of(c * n_chunk, n_chunk), n_chunk)
            return pltpu.make_async_copy(
                out_vm.at[c % 2], out_hbm.at[rows, cols], out_sems.at[c % 2]
            )

        def out_wait(c):
            pltpu.make_async_copy(
                out_vm.at[c % 2], out_vm.at[c % 2], out_sems.at[c % 2]
            ).wait()

        def down_chunk(par, c):
            """Output columns [c * n_chunk, +n_chunk) of the tile in buffers `par`,
            a piece of columns per dot."""
            for p0 in range(0, n_chunk, piece):
                cols = slice(p0, p0 + piece)
                acc = jnp.dot(
                    midq_vm[par], w2_vm[c, :, cols], preferred_element_type=f32
                )
                acc = acc * ms_vm[par]
                acc = acc * ws_vm[c, :, cols]
                routed = m_vm[par, c, :, cols].astype(f32) * routed_scale
                out_vm[c % 2, :, cols] = (acc + routed).astype(bf16)

        def reduce_chunk(parity, next_parity, pn, pb, r0):
            """Sum tokens [r0, r0 + _CHUNK) of the step in `parity`, issuing the
            same tokens' rows of the step `lead` ahead (flat table offset pn)."""
            for t in range(_CHUNK):
                for k in range(topk):
                    start_row(pn + route_off(t, k), next_parity, r0 + t, k)
                acc = None
                for k in range(topk):
                    term = (
                        rows_vm[parity, k * tb + r0 + t].astype(f32)
                        * coef_sm[pb + route_off(t, k)]
                    )
                    acc = term if acc is None else acc + term
                assert acc is not None
                sum_vm[r0 + t] = acc.astype(bf16)

        def one_step(step, carry):
            parity = step % PARITIES
            tile, u = step // per_tile, step % per_tile
            pn = step_base(jnp.minimum(step + LEAD, steps - 1))
            pb = step_base(step)
            rows_wait(parity)

            @pl.when(u == 0)
            def _():
                for cp in tile_inputs(tile):
                    cp.start()

            @pl.when(jnp.logical_and(u == 0, tile >= 1))
            def _():
                for cp in tile_inputs(tile - 1):
                    cp.wait()

            @pl.when(jnp.logical_and(tile >= 1, (tile - 1) * per_tile + u >= 2))
            def _():
                out_wait(u)

            # One straight-line region (no loop or branch inside): the sums and
            # the previous tile's chunk are scheduled together. In tile 0 the
            # chunk reads unwritten buffers and is never copied out.
            for j in range(tb // _CHUNK):
                step_off = route_off(j * _CHUNK, 0)
                reduce_chunk(
                    parity,
                    (step + LEAD) % PARITIES,
                    pn + step_off,
                    pb + step_off,
                    j * _CHUNK,
                )
            down_chunk((tile + 1) % 2, u)
            for g in range(tb // _CHUNK):
                full = sum_vm[pl.ds(g * _CHUNK, _CHUNK)].reshape(_CHUNK, hidden)
                rows = pl.ds(pl.multiple_of(u * tb + g * _CHUNK, _CHUNK), _CHUNK)
                for c in range(per_tile):
                    m_vm[tile % 2, c, rows] = full[:, c * n_chunk : (c + 1) * n_chunk]

            @pl.when(tile >= 1)
            def _():
                out_copy(tile - 1, u).start()

            return carry

        # The down weight and its column scales, once, as per_tile column chunks.
        for c in range(per_tile):
            cols = pl.ds(c * n_chunk, n_chunk)
            pltpu.make_async_copy(w2_hbm.at[:, cols], w2_vm.at[c], w_sems.at[0]).start()
            pltpu.make_async_copy(ws_hbm.at[:, cols], ws_vm.at[c], w_sems.at[1]).start()
        for p in range(LEAD):
            for i in range(tb):
                for k in range(topk):
                    start_row(step_base(p) + route_off(i, k), p, i, k)
        pltpu.make_async_copy(w2_vm, w2_vm, w_sems.at[0]).wait()
        pltpu.make_async_copy(ws_vm, ws_vm, w_sems.at[1]).wait()
        lax.fori_loop(0, steps, one_step, jnp.int32(0))
        last = tiles - 1
        for cp in tile_inputs(last):
            cp.wait()
        for c in range(per_tile):
            out_wait(c)
            down_chunk(last % 2, c)
            out_copy(last, c).start()
        # The last LEAD steps re-issued the last step's rows (steps % PARITIES
        # == 0 puts them in parities 0 .. LEAD - 1).
        for p in range(LEAD):
            rows_wait(p)
        for p in range(2):
            out_wait(p)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[hbm] * 5,
            out_specs=hbm,
            scratch_shapes=(
                *(
                    pltpu.VMEM(shape, dtype)
                    for shape, dtype in _vmem_buffers(
                        topk, hidden, inter, tile_rows, step_tokens
                    )
                ),
                pltpu.SemaphoreType.DMA((PARITIES,)),
                pltpu.SemaphoreType.DMA((2, 2)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
            grid=(),
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), bf16),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=v2_host.vmem_limit(), disable_bounds_checks=True
        ),
        name=f"moe_combine_shared_down_t{tokens}_k{topk}_m{tile_rows}_s{tb}",
    )

    def fn(slab, coef, pos, mid_q, mid_scale, w2, w2_scale):
        table = (tokens * topk // _LANES, _LANES) if tile_order else (tokens, topk)
        assert pos.shape == table and coef.shape == table, (pos.shape, coef.shape)
        assert mid_q.shape == (tokens, inter) and mid_scale.shape == (tokens, 1)
        assert w2.shape == (inter, hidden) and w2_scale.shape == (hidden,)
        return call(
            pos.astype(jnp.int32).reshape(-1),
            coef.astype(f32).reshape(-1),
            slab,
            mid_q,
            mid_scale.astype(f32),
            w2,
            w2_scale.astype(f32).reshape(1, hidden),
        )

    return fn
