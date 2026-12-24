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
"""Typed access to byte-regions of the unified KV pool.

The pool is the stock attention-shaped KV cache
`(num_blocks, block_size, num_kv_heads * 2, head_size)` in the KV dtype —
the one tensor per physical buffer that every sharing layer receives.
Attention consumes it natively. Consumers that pack other element types
into a block's byte-region (the GDN SSM and Conv states) go
through these adapters: per-request gather/scatter of a token-range,
reinterpreted in VMEM via Mosaic `ref.bitcast` when the element type
differs — the only place a cross-dtype view is free on TPU (an XLA-level
bitcast of a pool slice forces a pool-sized layout copy per step).

Regions are token-ranges `[tok0, tok0 + ntok)` within a block. Aligned
ranges (`tok0 % ntok == 0`) are served by a single block spec covering
exactly the region, so one grid step moves only the region's bytes;
unaligned ranges decompose into aligned gcd-sized chunks. Scatters alias
the pool in place (`input_output_aliases`); the unwritten complement is
preserved via the HBM alias, with no read-modify-write.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import typed_ldst


def _pool_geometry(pool):
    """(block_size, payload dims between token and lane, lanes)."""
    assert pool.ndim >= 3, pool.shape
    return pool.shape[1], tuple(pool.shape[2:-1]), pool.shape[-1]


def _bitcast_payload(payload: tuple[int, ...], pool_dtype, out_dtype):
    """Payload dims of a region block after an in-kernel bitcast.

    Mosaic ``ref.bitcast`` rescales the second-minor dim by the
    element-size ratio: the last payload dim, or — for a 3-D pool
    ``(nb, rows, lanes)`` whose block ref is already 2-D — the token/row
    dim itself (handled by the callers via ``_out_rows``).
    """
    elem_in = jnp.dtype(pool_dtype).itemsize
    elem_out = jnp.dtype(out_dtype).itemsize
    if not payload:
        return payload
    last = payload[-1] * elem_in
    assert last % elem_out == 0, (payload, pool_dtype, out_dtype)
    return payload[:-1] + (last // elem_out,)


def _rescale_rows(rows: int, pool_dtype, out_dtype) -> int:
    elem_in = jnp.dtype(pool_dtype).itemsize
    elem_out = jnp.dtype(out_dtype).itemsize
    scaled = rows * elem_in
    assert scaled % elem_out == 0, (rows, pool_dtype, out_dtype)
    return scaled // elem_out


def _out_rows(payload: tuple[int, ...], ntok: int) -> int:
    rows = ntok
    for dim in payload:
        rows *= dim
    return rows


def _lane_regroup(rows: int, lanes: int, out_lanes: int | None) -> tuple[int, int, int]:
    """(lane_split, rows, lanes) of a typed region read ``out_lanes`` wide
    instead of at the pool's lane width.

    A narrower width (a divisor of the pool's lanes) splits each row in
    place; row-major bytes, and so the pool layout, are unchanged.
    """
    if out_lanes is None or out_lanes == lanes:
        return 1, rows, lanes
    if out_lanes > lanes:
        raise ValueError(
            f"typed view of {out_lanes} lanes is wider than the pool's {lanes} lanes"
        )
    assert lanes % out_lanes == 0, (lanes, out_lanes)
    lane_split = lanes // out_lanes
    return lane_split, rows * lane_split, out_lanes


def gather_region(
    pool,
    state_indices,
    *,
    tok0: int,
    ntok: int,
    out_dtype,
    out_lanes: int | None = None,
    split: int = 1,
):
    """Per-request typed read of a pool token-range.

    ``split`` > 1 addresses a MANAGER-block token range on a pool born at
    kernel granularity (a manager block is `split` consecutive kernel
    blocks; ``state_indices`` are manager ids): whole-kernel-block ranges
    go through one DMA window per request; a range inside a single kernel
    block goes through the plain path at the kernel-block offset. Ranges
    that straddle kernel blocks partially are unsupported (no current
    region shape needs them).

    Plain path (split == 1): per-request typed read of a pool token-range.

    pool: (num_blocks, block_size, heads2, lanes) KV dtype.
    state_indices: (num_reqs,) int32 block ids.
    returns: (num_reqs, rows, out_lanes or lanes) out_dtype. With
    ``out_lanes`` (a divisor of the pool's lane count) the kernel splits
    lanes in place, so callers reshaping to a narrower-lane state shape
    pay no XLA lane-crossing relayout; the remaining outside reshape is
    lane-preserving (free). An ``out_lanes`` wider than the pool's lanes
    raises ``ValueError``.
    """
    if split > 1:
        kernel_bs = pool.shape[1]
        if tok0 % kernel_bs == 0 and ntok % kernel_bs == 0:
            return _gather_window(
                pool,
                state_indices,
                split=split,
                kb0=tok0 // kernel_bs,
                nblocks=ntok // kernel_bs,
                out_dtype=out_dtype,
                out_lanes=out_lanes,
            )
        kb, local0 = divmod(tok0, kernel_bs)
        if local0 + ntok > kernel_bs:
            raise NotImplementedError(
                "region partially straddles kernel blocks: "
                f"tok0={tok0} ntok={ntok} kernel_block={kernel_bs}"
            )
        return gather_region(
            pool,
            state_indices * split + kb,
            tok0=local0,
            ntok=ntok,
            out_dtype=out_dtype,
            out_lanes=out_lanes,
        )

    na = state_indices.shape[0]
    block_size, payload, lanes = _pool_geometry(pool)
    assert tok0 + ntok <= block_size
    # Unaligned regions (tok0 % ntok != 0) move as chunks of
    # g = gcd(tok0, ntok) tokens, one grid step per (request, chunk) pair of
    # a single pallas_call — chaining one aliased call per chunk would race
    # on the shared pool buffer. The output keeps one row-block per chunk so
    # the block dims stay equal to the array dims (Pallas's escape hatch for
    # sub-8 rows).
    g = ntok if tok0 % ntok == 0 else math.gcd(tok0, ntok)
    chunks = ntok // g
    same_dtype = jnp.dtype(pool.dtype) == jnp.dtype(out_dtype)
    out_payload = (
        payload if same_dtype else _bitcast_payload(payload, pool.dtype, out_dtype)
    )
    out_rows = _out_rows(out_payload, g)
    if not payload and not same_dtype:
        # 3-D pool: the block ref is 2-D and the bitcast rescales the
        # token/row dim itself (the old validated sublane convention).
        out_rows = _rescale_rows(g, pool.dtype, out_dtype)
    lane_split, out_rows, o_lanes = _lane_regroup(out_rows, lanes, out_lanes)
    pad = (0,) * (len(payload) + 1)

    def _kernel(sidx_ref, pool_ref, o_ref):
        o_ref[...] = typed_ldst.load_typed(
            pool_ref.at[0],
            view_dtype=out_dtype,
            lane_split=lane_split,
        )[None]

    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(na * chunks,),
            in_specs=[
                pl.BlockSpec(
                    (1, g) + payload + (lanes,),
                    lambda p, s: (s[p // chunks], (tok0 + (p % chunks) * g) // g) + pad,
                )
            ],
            out_specs=pl.BlockSpec((1, out_rows, o_lanes), lambda p, s: (p, 0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((na * chunks, out_rows, o_lanes), out_dtype),
    )(state_indices, pool).reshape(na, chunks * out_rows, o_lanes)


def _gather_window(
    pool,
    mgr_indices,
    *,
    split: int,
    kb0: int,
    nblocks: int,
    out_dtype,
    out_lanes: int | None = None,
):
    """Typed read of `nblocks` whole kernel blocks inside each request's
    manager block, one grid step and ONE DMA window per request.

    The pool is born at kernel granularity; a manager block is `split`
    consecutive kernel blocks (upstream map_to_kernel_blocks), so the
    window (split, block_size, ...) indexed by the manager id is always
    aligned (element offset = mgr * split). Reading the whole manager
    window costs a little extra DMA but restores the single-window-per-
    request shape whose per-window setup dominates the region cost.
    """
    assert kb0 >= 0 and kb0 + nblocks <= split, (kb0, nblocks, split)
    na = mgr_indices.shape[0]
    block_size, payload, lanes = _pool_geometry(pool)
    same_dtype = jnp.dtype(pool.dtype) == jnp.dtype(out_dtype)
    out_payload = (
        payload if same_dtype else _bitcast_payload(payload, pool.dtype, out_dtype)
    )
    rows_pb = _out_rows(out_payload, block_size)
    if not payload and not same_dtype:
        rows_pb = _rescale_rows(block_size, pool.dtype, out_dtype)
    lane_split, rows_pb, o_lanes = _lane_regroup(rows_pb, lanes, out_lanes)
    pad = (0,) * (len(payload) + 1)

    def _kernel(sidx_ref, pool_ref, o_ref):
        for j in range(nblocks):
            o_ref[0, j * rows_pb : (j + 1) * rows_pb, :] = typed_ldst.load_typed(
                pool_ref.at[kb0 + j],
                view_dtype=out_dtype,
                lane_split=lane_split,
            )

    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(na,),
            in_specs=[
                pl.BlockSpec(
                    (split, block_size) + payload + (lanes,),
                    lambda i, s: (s[i], 0) + pad,
                )
            ],
            out_specs=pl.BlockSpec(
                (1, nblocks * rows_pb, o_lanes), lambda i, s: (i, 0, 0)
            ),
        ),
        out_shape=jax.ShapeDtypeStruct((na, nblocks * rows_pb, o_lanes), out_dtype),
    )(mgr_indices, pool)


def _scatter_window(pool, vals, mgr_indices, *, split: int, kb0: int, nblocks: int):
    """Typed write of `nblocks` whole kernel blocks inside each request's
    manager block (in place), one grid step per request; vals is the
    gather shape. The aliased output window covers the whole
    manager block, so the non-region kernel blocks are copied through
    from the aliased input to satisfy the full-write rule.
    """
    assert kb0 >= 0 and kb0 + nblocks <= split, (kb0, nblocks, split)
    na = mgr_indices.shape[0]
    block_size, payload, lanes = _pool_geometry(pool)
    same_dtype = jnp.dtype(pool.dtype) == jnp.dtype(vals.dtype)
    val_payload = (
        payload if same_dtype else _bitcast_payload(payload, pool.dtype, vals.dtype)
    )
    rows_pb = _out_rows(val_payload, block_size)
    if not payload and not same_dtype:
        rows_pb = _rescale_rows(block_size, pool.dtype, vals.dtype)
    v_lanes = vals.shape[-1]
    lane_split, v_rows_pb, _ = _lane_regroup(rows_pb, lanes, v_lanes)
    assert vals.shape == (na, nblocks * v_rows_pb, v_lanes), (
        vals.shape,
        nblocks,
        v_rows_pb,
        v_lanes,
    )
    pad = (0,) * (len(payload) + 1)

    def _kernel(sidx_ref, val_ref, pool_in_ref, pool_out_ref):
        for j in range(split):
            if kb0 <= j < kb0 + nblocks:
                typed_ldst.store_typed(
                    pool_out_ref.at[j],
                    val_ref[0, (j - kb0) * v_rows_pb : (j - kb0 + 1) * v_rows_pb, :],
                    lane_split=lane_split,
                )
            else:
                # full-write rule: pass the untouched kernel blocks through
                pool_out_ref.at[j][...] = pool_in_ref.at[j][...]

    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(na,),
            in_specs=[
                pl.BlockSpec((1, nblocks * v_rows_pb, v_lanes), lambda i, s: (i, 0, 0)),
                pl.BlockSpec(
                    (split, block_size) + payload + (lanes,),
                    lambda i, s: (s[i], 0) + pad,
                ),
            ],
            out_specs=pl.BlockSpec(
                (split, block_size) + payload + (lanes,), lambda i, s: (s[i], 0) + pad
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={2: 0},
    )(mgr_indices, vals, pool)


def scatter_region(pool, vals, state_indices, *, tok0: int, ntok: int, split: int = 1):
    """Per-request typed write of a pool token-range (in place); mirrors
    ``gather_region`` including the ``split`` manager-range routing.

    pool: (num_blocks, block_size, heads2, lanes) KV dtype (aliased;
    unwritten bytes preserved).
    vals: (num_reqs, rows, out_lanes) — the gather_region shape.
    returns: the updated pool.
    """
    if split > 1:
        kernel_bs = pool.shape[1]
        if tok0 % kernel_bs == 0 and ntok % kernel_bs == 0:
            return _scatter_window(
                pool,
                vals,
                state_indices,
                split=split,
                kb0=tok0 // kernel_bs,
                nblocks=ntok // kernel_bs,
            )
        kb, local0 = divmod(tok0, kernel_bs)
        if local0 + ntok > kernel_bs:
            raise NotImplementedError(
                "region partially straddles kernel blocks: "
                f"tok0={tok0} ntok={ntok} kernel_block={kernel_bs}"
            )
        return scatter_region(
            pool, vals, state_indices * split + kb, tok0=local0, ntok=ntok
        )

    na = state_indices.shape[0]
    block_size, payload, lanes = _pool_geometry(pool)
    assert tok0 + ntok <= block_size
    # Unaligned regions move as aligned gcd-sized chunks, one grid step per
    # (request, chunk) pair; see gather_region.
    g = ntok if tok0 % ntok == 0 else math.gcd(tok0, ntok)
    chunks = ntok // g
    same_dtype = jnp.dtype(pool.dtype) == jnp.dtype(vals.dtype)
    val_payload = (
        payload if same_dtype else _bitcast_payload(payload, pool.dtype, vals.dtype)
    )
    out_rows = _out_rows(val_payload, g)
    if not payload and not same_dtype:
        out_rows = _rescale_rows(g, pool.dtype, vals.dtype)
    v_lanes = vals.shape[-1]
    # Vals in the gather out_lanes shape are regrouped back to the pool's
    # lanes in-kernel, preserving row-major order.
    lane_split, v_rows, _ = _lane_regroup(out_rows, lanes, v_lanes)
    assert vals.shape == (na, chunks * v_rows, v_lanes), (
        vals.shape,
        chunks * v_rows,
        v_lanes,
    )
    pad = (0,) * (len(payload) + 1)

    def _kernel(sidx_ref, val_ref, pool_in_ref, pool_out_ref):
        # The output block covers exactly the region chunk and is fully
        # written; the complement is preserved via the HBM alias.
        typed_ldst.store_typed(
            pool_out_ref.at[0],
            val_ref[0],
            lane_split=lane_split,
        )

    return pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(na * chunks,),
            in_specs=[
                pl.BlockSpec((1, v_rows, v_lanes), lambda p, s: (p, 0, 0)),
                # Aliased with the output; never read, so leave it in HBM.
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(
                (1, g) + payload + (lanes,),
                lambda p, s: (s[p // chunks], (tok0 + (p % chunks) * g) // g) + pad,
            ),
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={2: 0},
    )(state_indices, vals.reshape(na * chunks, v_rows, v_lanes), pool)


def copy_pairs_in_pool(src_indices, dst_indices, num_blocks: int):
    """True for each copy pair whose src and dst are both in `[0, num_blocks)`."""
    return (
        (src_indices >= 0)
        & (src_indices < num_blocks)
        & (dst_indices >= 0)
        & (dst_indices < num_blocks)
    )


def null_out_of_range_pairs(src_indices, dst_indices, num_blocks: int, *, in_pool=None):
    """Replaces every copy pair with an index outside `[0, num_blocks)` by `(0, 0)`.

    Block 0 is vLLM's reserved null block and `(0, 0)` is the copy's padding
    pair: it copies the null block onto itself, so a replaced pair writes
    nothing outside the pool and changes no block in it. A pair with both
    indices in range is returned unchanged.

    `in_pool`, if given, must be `copy_pairs_in_pool(src_indices, dst_indices,
    num_blocks)`. A caller that also needs that mask passes it, so that it is
    computed once.
    """
    if in_pool is None:
        in_pool = copy_pairs_in_pool(src_indices, dst_indices, num_blocks)
    return (
        jnp.where(in_pool, src_indices, jnp.zeros_like(src_indices)),
        jnp.where(in_pool, dst_indices, jnp.zeros_like(dst_indices)),
    )


def _replaced_pair_message(num_blocks: int) -> str:
    return (
        f"block copy: (src, dst) pair outside [0, {num_blocks}) replaced by the "
        "(0, 0) padding pair"
    )


def _report_on_host(num_blocks, in_pool, src_indices, dst_indices):
    jax.debug.callback(
        functools.partial(_raise_on_replaced_pairs, num_blocks),
        in_pool,
        src_indices,
        dst_indices,
    )
    return jnp.zeros((), jnp.int32)


def _raise_on_replaced_pairs(num_blocks, in_pool, src_indices, dst_indices):
    bad = np.flatnonzero(~np.asarray(in_pool))
    if bad.size:
        pairs = [(int(src_indices[i]), int(dst_indices[i])) for i in bad[:8]]
        raise RuntimeError(
            f"{_replaced_pair_message(num_blocks)}: {bad.size} pair(s), "
            f"first ones: {pairs}"
        )


def copy_blocks(
    pool, src_indices, dst_indices, *, vmem_budget_bytes: int | None = None
):
    """Whole-block copies within the pool: pool[dst[i]] = pool[src[i]].

    Seeds a request's new mamba state block from its previous one whenever
    the block-table-derived state block advances (chunked-prefill boundary,
    decode crossing, or prefix-cache resume). Pairs with src == dst are
    skipped in the kernel without issuing HBM DMAs so padding pairs skip both
    HBM transfers.

    Valid indices are `[0, pool.shape[0])`. A pair whose src or dst is
    outside that range is replaced by the `(0, 0)` padding pair
    (`null_out_of_range_pairs`) and changes no block. Pairs inside the pool
    are copied unchanged.

    When `vmem_budget_bytes` is given, the FIFO ring scratch budget scales up to
    `min(8, vmem_budget_bytes // block_bytes)` slots; otherwise a 32 MiB
    default fits half of 64 MiB VMEM. Whenever ring scratch exceeds 16 MiB
    (the smallest default compile-time scoped VMEM limit across supported TPU
    generations, including TPU v5e/v5p),
    `pltpu.CompilerParams(vmem_limit_bytes=budget * 2)` is set so Pallas raises
    its default compile-time scoped VMEM cap automatically without XLA flags.

    Replaced pairs are reported only when `pl.enable_debug_checks` is set as
    the program is traced; otherwise nothing is added to the program. With it
    set, the report depends on where the program runs:
    - on TPU, the copy kernel runs `pl.debug_check` on each pair, like the
      other kernel debug checks, so a replaced pair fails the kernel's check;
    - on the host (CPU, including Pallas's TPU interpret mode, where
      `pl.debug_check` does nothing), a host callback raises `RuntimeError`
      naming the first replaced pairs.
    """
    num_blocks = pool.shape[0]
    in_pool = copy_pairs_in_pool(src_indices, dst_indices, num_blocks)
    src, dst = null_out_of_range_pairs(
        src_indices, dst_indices, num_blocks, in_pool=in_pool
    )
    if not pl.enable_debug_checks.value:
        return _copy_blocks_unchecked(
            pool, src, dst, vmem_budget_bytes=vmem_budget_bytes
        )
    # The callback only where it can run: a TPU program holds none.
    checked = lax.platform_dependent(
        in_pool,
        src_indices,
        dst_indices,
        cpu=functools.partial(_report_on_host, num_blocks),
        default=lambda *_: jnp.zeros((), jnp.int32),
    )
    # `checked` is always 0. Adding it makes the copy depend on the report, so
    # the report runs before the kernel; do not drop it as a no-op.
    return _copy_blocks_unchecked(
        pool,
        src + checked.astype(src.dtype),
        dst,
        in_pool=in_pool,
        vmem_budget_bytes=vmem_budget_bytes,
    )


_COPY_RING_MAX_SLOTS = 8
# Smallest default compile-time scoped VMEM limit across supported TPU
# generations (16 MiB on TPU v5e/v5p, 32 MiB on TPU v6e).
_COPY_MIN_SCOPED_VMEM_BYTES = 16 << 20
# Fits half of the smallest supported 64 MiB TPU VMEM.
_COPY_DEFAULT_RING_BUDGET_BYTES = 32 << 20


def _copy_ring_slots(pool, na: int, vmem_budget_bytes: int | None = None) -> int:
    """Returns the FIFO ring slot count for `_copy_blocks_unchecked`.

    Uses up to 8 VMEM slots within `vmem_budget_bytes` (32 MiB default),
    falling back to `1` (`grid=(na,)` single-slot) when `na <= 1` or when two
    slots do not fit in the budget.
    """
    block_bytes = math.prod(pool.shape[1:]) * jnp.dtype(pool.dtype).itemsize
    if na <= 1:
        return 1
    budget = (
        _COPY_DEFAULT_RING_BUDGET_BYTES
        if vmem_budget_bytes is None
        else vmem_budget_bytes
    )
    return min(na, _COPY_RING_MAX_SLOTS, max(1, budget // block_bytes))


def _copy_if_different(pool_in_ref, pool_out_ref, vmem_ref, dma_sem, s, d, trailing):
    @pl.when(s != d)
    def _():
        # Sequential in-then-out DMA preserves semantics when dst[i] == src[i + 1]
        # while skipping HBM transfers for padded src == dst pairs. An explicit
        # DMA semaphore in scratch_shapes avoids pl.run_scoped so CPU-only TPU
        # lowering tests do not require live TPU device info.
        src_slice = pool_in_ref.at[(pl.ds(s, 1),) + trailing]
        dst_slice = pool_out_ref.at[(pl.ds(d, 1),) + trailing]
        in_copy = pltpu.make_async_copy(src_slice, vmem_ref, dma_sem)
        in_copy.start()
        in_copy.wait()
        out_copy = pltpu.make_async_copy(vmem_ref, dst_slice, dma_sem)
        out_copy.start()
        out_copy.wait()


def _run_ring_copy_loop(
    src_ref,
    dst_ref,
    ok_ref,
    pool_in_ref,
    pool_out_ref,
    vmem_ref,
    in_sems,
    out_sems,
    na: int,
    num_slots: int,
    trailing,
    message: str | None,
):
    """Unified N-slot FIFO HBM->VMEM->HBM ring copy inside grid=(1,).

    Keeps up to `read_lead = max(1, num_slots // 2)` reads in flight ahead of
    write promotion (`in_copy` on `priority=0`, `out_copy` on `priority=1`),
    preventing cold read-queue drains across contiguous real pairs while
    draining in-flight slots cleanly on RAW or WAW hazards (FIFO promotion
    already orders WAR).
    """
    read_lead = max(1, num_slots // 2)
    zero, one, two = jnp.int32(0), jnp.int32(1), jnp.int32(2)
    n_i32 = jnp.int32(num_slots)

    def _slot(slot):
        return vmem_ref.at[(pl.ds(slot, 1),) + trailing]

    def _pin(idx):
        return pool_in_ref.at[(pl.ds(idx, 1),) + trailing]

    def _pout(idx):
        return pool_out_ref.at[(pl.ds(idx, 1),) + trailing]

    def _pick(vals, idx):
        out = vals[0]
        for k in range(1, num_slots):
            out = jnp.where(idx == jnp.int32(k), vals[k], out)
        return out

    def _drain(w_head, r_head, in_cnt, out_cnt, slot_src, slot_dst):
        # `_step_real` promotes as soon as `in_cnt == read_lead`, so at most
        # `read_lead - 1` reads can still be pending promotion here.
        for step in range(read_lead - 1):
            slot = (r_head + jnp.int32(step)) % n_i32
            s_k = _pick(slot_src, slot)
            d_k = _pick(slot_dst, slot)

            @pl.when(jnp.int32(step) < in_cnt)
            def _(slot=slot, s_k=s_k, d_k=d_k):
                pltpu.make_async_copy(_pin(s_k), _slot(slot), in_sems.at[slot]).wait()
                pltpu.make_async_copy(_slot(slot), _pout(d_k), out_sems.at[slot]).start(
                    priority=1
                )

        total = in_cnt + out_cnt
        for step in range(num_slots):
            slot = (w_head + jnp.int32(step)) % n_i32
            d_k = _pick(slot_dst, slot)

            @pl.when(jnp.int32(step) < total)
            def _(slot=slot, d_k=d_k):
                pltpu.make_async_copy(_slot(slot), _pout(d_k), out_sems.at[slot]).wait()

    def _step_real(s, d, carry):
        w_head, r_head, free_head, in_cnt, out_cnt, slot_src, slot_dst, slot_state = (
            carry
        )
        # WAR (d == slot_src[k]) needs no drain: FIFO promotion waits on every
        # older read before a newer pair starts writing.
        hazard = jnp.bool_(False)
        for k in range(num_slots):
            active = slot_state[k] != zero
            hazard = hazard | (active & ((s == slot_dst[k]) | (d == slot_dst[k])))

        @pl.when(hazard)
        def _():
            _drain(w_head, r_head, in_cnt, out_cnt, slot_src, slot_dst)

        w_head = jnp.where(hazard, zero, w_head)
        r_head = jnp.where(hazard, zero, r_head)
        free_head = jnp.where(hazard, zero, free_head)
        in_cnt = jnp.where(hazard, zero, in_cnt)
        out_cnt = jnp.where(hazard, zero, out_cnt)
        slot_state = tuple(jnp.where(hazard, zero, st) for st in slot_state)

        need_pop = (in_cnt + out_cnt) == n_i32
        w_dst = _pick(slot_dst, w_head)

        @pl.when(need_pop)
        def _():
            pltpu.make_async_copy(
                _slot(w_head), _pout(w_dst), out_sems.at[w_head]
            ).wait()

        slot_state = tuple(
            jnp.where(need_pop & (w_head == jnp.int32(k)), zero, slot_state[k])
            for k in range(num_slots)
        )
        w_head = jnp.where(need_pop, (w_head + one) % n_i32, w_head)
        out_cnt = jnp.where(need_pop, out_cnt - one, out_cnt)

        pltpu.make_async_copy(_pin(s), _slot(free_head), in_sems.at[free_head]).start()

        slot_src = tuple(
            jnp.where(free_head == jnp.int32(k), s, slot_src[k])
            for k in range(num_slots)
        )
        slot_dst = tuple(
            jnp.where(free_head == jnp.int32(k), d, slot_dst[k])
            for k in range(num_slots)
        )
        slot_state = tuple(
            jnp.where(free_head == jnp.int32(k), one, slot_state[k])
            for k in range(num_slots)
        )
        free_head = (free_head + one) % n_i32
        in_cnt = in_cnt + one

        need_promote = in_cnt >= jnp.int32(read_lead)
        r_src = _pick(slot_src, r_head)
        r_dst = _pick(slot_dst, r_head)

        @pl.when(need_promote)
        def _():
            pltpu.make_async_copy(_pin(r_src), _slot(r_head), in_sems.at[r_head]).wait()
            pltpu.make_async_copy(
                _slot(r_head), _pout(r_dst), out_sems.at[r_head]
            ).start(priority=1)

        slot_state = tuple(
            jnp.where(need_promote & (r_head == jnp.int32(k)), two, slot_state[k])
            for k in range(num_slots)
        )
        r_head = jnp.where(need_promote, (r_head + one) % n_i32, r_head)
        in_cnt = jnp.where(need_promote, in_cnt - one, in_cnt)
        out_cnt = jnp.where(need_promote, out_cnt + one, out_cnt)
        return (
            w_head,
            r_head,
            free_head,
            in_cnt,
            out_cnt,
            slot_src,
            slot_dst,
            slot_state,
        )

    def _body(i, carry):
        if ok_ref is not None:
            pl.debug_check(ok_ref[i] != 0, message)
        s = src_ref[i]
        d = dst_ref[i]
        return lax.cond(
            s != d,
            lambda args: _step_real(*args),
            lambda args: args[2],
            (s, d, carry),
        )

    init_carry = (
        zero,
        zero,
        zero,
        zero,
        zero,
        (zero,) * num_slots,
        (zero,) * num_slots,
        (zero,) * num_slots,
    )
    w_head, r_head, _, in_cnt, out_cnt, slot_src, slot_dst, _ = lax.fori_loop(
        0, na, _body, init_carry
    )

    @pl.when((in_cnt + out_cnt) > zero)
    def _():
        _drain(w_head, r_head, in_cnt, out_cnt, slot_src, slot_dst)


def _copy_blocks_unchecked(
    pool,
    src_indices,
    dst_indices,
    in_pool=None,
    *,
    vmem_budget_bytes: int | None = None,
):
    """The copy kernel of `copy_blocks`. It does no bounds checks: every index
    must be inside the pool. With `in_pool`, every pair also runs
    `pl.debug_check` on its entry. Pairs with src == dst skip both HBM DMAs
    inside the kernel; multi-pair launches within the scratch budget stream
    through an N-slot FIFO ring overlapping reads (`priority=0`) and writes
    (`priority=1`). Whenever ring scratch exceeds 16 MiB,
    `CompilerParams(vmem_limit_bytes=budget * 2)` is passed so Pallas raises
    its default scoped VMEM cap across supported TPU generations."""
    na = src_indices.shape[0]
    if na == 0:
        return pool
    block_shape = (1,) + pool.shape[1:]
    trailing = (slice(None),) * (pool.ndim - 1)
    num_slots = _copy_ring_slots(pool, na, vmem_budget_bytes=vmem_budget_bytes)
    budget = (
        _COPY_DEFAULT_RING_BUDGET_BYTES
        if vmem_budget_bytes is None
        else vmem_budget_bytes
    )
    block_bytes = math.prod(pool.shape[1:]) * jnp.dtype(pool.dtype).itemsize
    scratch_bytes = num_slots * block_bytes
    compiler_params = (
        pltpu.CompilerParams(vmem_limit_bytes=budget * 2)
        if scratch_bytes > _COPY_MIN_SCOPED_VMEM_BYTES
        else None
    )
    message = None if in_pool is None else _replaced_pair_message(pool.shape[0])

    if num_slots == 1:
        scratch = [pltpu.VMEM(block_shape, pool.dtype), pltpu.SemaphoreType.DMA(())]
        grid = (na,)

        def _body_impl(
            src_ref, dst_ref, ok_ref, pool_in_ref, pool_out_ref, vmem_ref, dma_sem
        ):
            i = pl.program_id(0)
            if ok_ref is not None:
                pl.debug_check(ok_ref[i] != 0, message)
            _copy_if_different(
                pool_in_ref,
                pool_out_ref,
                vmem_ref,
                dma_sem,
                src_ref[i],
                dst_ref[i],
                trailing,
            )

    else:
        scratch = [
            pltpu.VMEM((num_slots,) + pool.shape[1:], pool.dtype),
            (
                pltpu.SemaphoreType.DMA((num_slots,)),
                pltpu.SemaphoreType.DMA((num_slots,)),
            ),
        ]
        grid = (1,)

        def _body_impl(
            src_ref, dst_ref, ok_ref, pool_in_ref, pool_out_ref, vmem_ref, sems
        ):
            in_sems, out_sems = sems
            _run_ring_copy_loop(
                src_ref,
                dst_ref,
                ok_ref,
                pool_in_ref,
                pool_out_ref,
                vmem_ref,
                in_sems,
                out_sems,
                na,
                num_slots,
                trailing,
                message,
            )

    if in_pool is None:

        def _copy_kernel(src_ref, dst_ref, pool_in_ref, pool_out_ref, vmem, dma):
            _body_impl(src_ref, dst_ref, None, pool_in_ref, pool_out_ref, vmem, dma)

        prefetch_args = (src_indices, dst_indices)
    else:

        def _copy_kernel(
            src_ref, dst_ref, ok_ref, pool_in_ref, pool_out_ref, vmem, dma
        ):
            _body_impl(src_ref, dst_ref, ok_ref, pool_in_ref, pool_out_ref, vmem, dma)

        prefetch_args = (src_indices, dst_indices, in_pool.astype(jnp.int32))

    num_prefetch = len(prefetch_args)
    return pl.pallas_call(
        _copy_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=num_prefetch,
            grid=grid,
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        input_output_aliases={num_prefetch: 0},
        compiler_params=compiler_params,
    )(*prefetch_args, pool)
