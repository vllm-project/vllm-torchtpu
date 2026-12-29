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

"""Single-token GDN decode that streams per-sequence states through a VMEM ring.

The ring holds `num_groups` tiles of `seq_tile_size` sequences. A tile's states
are read into its slots, updated in place and written back from the same slots,
so the reads of the next `num_groups - 1` tiles and the writes of finished ones
stay in flight while one tile computes. Decode is bound by this state stream.
"""

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import compute_conv1d, compute_gdn, config, memory_ref

# Packed SMEM metadata rows, each `max_seqs` long, after the leading count.
_READ_IDX, _WRITE_IDX, _ROW, _R_SIZE, _HAS_INIT = range(5)
_NUM_ROWS = 5


def pack_metadata(
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    read_offsets: jax.Array | None,
    ckpt_indices: jax.Array,
    end_seq: jax.Array,
) -> jax.Array:
    """[num_seqs, then one `max_seqs`-long row per field above].

    `ckpt_indices` holds each sequence's state block (`state_indices` when
    there is no speculative decoding). Sequences read checkpoint
    `read_offsets`, or the first one when it is None (no XLA gather).
    """
    max_seqs = seq_lens.size
    all_seqs = jnp.arange(max_seqs)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    valid = all_seqs < end_seq
    rows = [None] * _NUM_ROWS
    # Same blocks as `_GranuleStateRef._ckpt_state_idx` with one checkpoint.
    rows[_READ_IDX] = (
        ckpt_indices[:, 0]
        if read_offsets is None
        else ckpt_indices[all_seqs, read_offsets]
    )
    rows[_WRITE_IDX] = ckpt_indices[:, 0]
    rows[_ROW] = query_start_loc[:-1]
    rows[_R_SIZE] = jnp.where(valid, query_lens, 0)
    rows[_HAS_INIT] = (seq_lens - query_lens) > 0
    return jnp.concat(
        [jnp.reshape(end_seq, (1,))] + [r.astype(jnp.int32) for r in rows]
    ).astype(jnp.int32)


def fits_in_vmem(cfg: config.GDNConfig) -> bool:
    """Whether the batch's activations, kept whole in VMEM, fit beside the ring.

    VMEM budget of one call: the ring takes up to half the limit
    (`batched_decode`), qkv/b/a and the output block up to an eighth (here),
    which leaves 3/8 for the conv/GDN weights (~40 KiB) and one tile's
    compute intermediates. Larger buckets (mixed prefill steps) keep the
    pipelined kernel, which streams rows from HBM.
    """
    row_bytes = (
        jnp.dtype(cfg.dtypes.act_in).itemsize
        * (cfg.dim_size + 2 * cfg.aligned_num_v_heads)
        + jnp.dtype(cfg.dtypes.act_out).itemsize * cfg.v_dim_size
    )
    return cfg.batch_size * row_bytes <= config.GDNConfig.get_vmem_limit_bytes() // 8


def _ring(
    meta_ref,
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    rec_slots,  # [R * T, n_v, d_k // packing, d_v] uint32
    conv_slots,  # [R * T, prev_kernel_size, 1, dim] conv dtype
    sems,  # DMA [2, R]: reads, writes of each group
    *,
    cfg: config.GDNConfig,
    num_groups: int,
    gather_rows: Callable[[list[jax.Array]], tuple[jax.Array, jax.Array, jax.Array]],
    emit_out: Callable[[list[jax.Array], list[jax.Array], jax.Array], None],
    init: Callable[[], None],
    finish: Callable[[], None] | None = None,
):
    """Streams every sequence's state through the VMEM ring and updates it.

    `gather_rows(rows)` returns the tile's qkv [T, 1, dim], b and a
    [T, 1, aligned_n_v] in f32; `emit_out(valid, rows, out)` takes the tile's
    f32 output [T, 1, n_v, d_v]. `init` runs once the first reads are in
    flight, `finish` after the last tile, while its writes are in flight.
    """
    if cfg.is_shared:
        conv_hbm = rec_hbm = states_ref
    else:
        conv_hbm, rec_hbm = states_ref
    tile = cfg.seq_tile_size
    num_slots = num_groups * tile
    max_seqs = (meta_ref.shape[0] - 1) // _NUM_ROWS
    num_seqs = meta_ref[0]
    num_tiles = pl.cdiv(num_seqs, tile)

    def meta(row, s):
        return meta_ref[1 + row * max_seqs + jnp.minimum(s, max_seqs - 1)]

    rec_w = memory_ref.state_granule_width(rec_hbm, cfg.is_shared)
    conv_w = memory_ref.state_granule_width(conv_hbm, cfg.is_shared)
    rec_hbm_g = memory_ref.granule_view(rec_hbm, rec_hbm.shape[:1], rec_w)
    conv_hbm_g = memory_ref.granule_view(conv_hbm, conv_hbm.shape[:1], conv_w)
    rec_vmem_g = memory_ref.granule_view(rec_slots, (num_slots,), rec_w)
    conv_vmem_g = memory_ref.granule_view(conv_slots, (num_slots,), conv_w)
    rec_g = rec_vmem_g.shape[1]
    conv_g = conv_vmem_g.shape[1]

    def tile_copies(t, field, to_hbm, fn, need_token):
        """Applies fn to each state copy of tile t's real sequences."""
        group = jax.lax.rem(t, num_groups)
        base = group * tile
        # One semaphore per group and direction; each wait counts its copy's bytes.
        sem = sems.at[int(to_hbm), group]
        for i in range(tile):
            s = t * tile + i
            ok = s < num_seqs
            if need_token:
                # Like `StateOutBufferedRef`, a sequence with no token keeps its state.
                ok = jnp.logical_and(ok, meta(_R_SIZE, s) > 0)

            @pl.when(ok)
            def _(s=s, i=i):
                blk = meta(field, s)
                slot = base + i
                pairs = (
                    (
                        rec_hbm_g.at[
                            pl.ds(blk, 1), pl.ds(cfg.recurrent_hbm_offset, rec_g)
                        ],
                        rec_vmem_g.at[pl.ds(slot, 1)],
                    ),
                    (
                        conv_hbm_g.at[
                            pl.ds(blk, 1), pl.ds(cfg.conv_hbm_offset, conv_g)
                        ],
                        conv_vmem_g.at[pl.ds(slot, 1)],
                    ),
                )
                for hbm, vmem in pairs:
                    src, dst = (vmem, hbm) if to_hbm else (hbm, vmem)
                    fn(pltpu.make_async_copy(src, dst, sem))

    def reads(t, fn):
        tile_copies(t, _READ_IDX, False, fn, need_token=False)

    def writes(t, fn):
        tile_copies(t, _WRITE_IDX, True, fn, need_token=True)

    def loop(lo, hi, fn):
        def step(t, carry):
            fn(t)
            return carry

        jax.lax.fori_loop(lo, hi, step, 0)

    loop(0, jnp.minimum(num_groups, num_tiles), lambda t: reads(t, lambda c: c.start()))

    init()
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)
    padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))
    k_off = cfg.num_kq_heads * cfg.kq_head_dim

    def heads(x, num, dim, off):
        return jnp.stack(
            [x[..., off + h * dim : off + (h + 1) * dim] for h in range(num)], axis=1
        )

    def body(t):
        base = jax.lax.rem(t, num_groups) * tile
        seqs = [t * tile + i for i in range(tile)]
        valid = [s < num_seqs for s in seqs]
        # Positions past num_seqs read row 0: their values are masked and
        # never stored.
        rows = [jnp.where(v, meta(_ROW, s), 0) for v, s in zip(valid, seqs)]
        r_sizes = [jnp.where(v, meta(_R_SIZE, s), 0) for v, s in zip(valid, seqs)]
        has_init = [meta(_HAS_INIT, s) != 0 for s in seqs]
        reads(t, lambda c: c.wait())

        prev_conv = jnp.concat(
            [
                jnp.where(has_init[i], conv_slots[pl.ds(base + i, 1)], 0)
                for i in range(tile)
            ],
            axis=0,
        ).astype(jnp.float32)
        qkv, b, a = gather_rows(rows)
        lhs = jnp.concat([prev_conv, qkv[:, None]], axis=1)
        real_sizes = jnp.stack(r_sizes)
        qkv_out, new_conv = compute_conv1d.causal_conv1d(
            real_sizes=real_sizes,
            lhs=lhs,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            cfg=cfg,
        )
        conv_slots[pl.ds(base, tile)] = new_conv[:, 0].astype(conv_slots.dtype)
        qkv_out = jax.nn.silu(qkv_out)  # [T, 1, 1, dim]

        def load_state(idx, h):
            st = pltpu.bitcast(rec_slots[base + idx, h], cfg.dtypes.recurrent_state)
            return jnp.where(has_init[idx], st.astype(jnp.float32), 0)

        def store_state(idx, h, st):
            rec_slots[base + idx, h] = pltpu.bitcast(
                st.astype(cfg.dtypes.recurrent_state), jnp.uint32
            )

        out = compute_gdn.recurrent_gdn_decode(
            real_sizes=real_sizes,
            q_compact=heads(qkv_out, cfg.num_kq_heads, cfg.kq_head_dim, 0),
            k_compact=heads(qkv_out, cfg.num_kq_heads, cfg.kq_head_dim, k_off),
            v_compact=heads(qkv_out, cfg.num_v_heads, cfg.v_head_dim, 2 * k_off),
            b_compact=b[:, None, None],
            a_compact=a[:, None, None],
            load_state=load_state,
            store_state=store_state,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
        )
        emit_out(valid, rows, out)

        writes(t, lambda c: c.start())

        # Refill the previous group once its writes are done.
        prev = t - 1
        nxt = prev + num_groups

        @pl.when(jnp.logical_and(prev >= 0, nxt < num_tiles))
        def _():
            writes(prev, lambda c: c.wait())
            reads(nxt, lambda c: c.start())

    loop(0, num_tiles, body)
    if finish is not None:
        finish()

    # Writes of the last `num_groups` tiles were never waited in the loop.
    loop(
        jnp.maximum(num_tiles - num_groups, 0),
        num_tiles,
        lambda t: writes(t, lambda c: c.wait()),
    )


def _kernel(
    meta_ref,
    qkv_ref,  # [N, 1, dim] f32
    b_ref,  # [N, 1, aligned_n_v] f32
    a_ref,  # [N, 1, aligned_n_v] f32
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    out_ref,  # [N, n_v, d_v]
    states_out_ref,
    rec_slots,
    conv_slots,
    sems,
    *,
    cfg: config.GDNConfig,
    num_groups: int,
):
    del states_out_ref  # Aliased to states_ref.

    def init():
        out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)

    def gather_rows(rows):
        def gather(ref):
            return jnp.concat([ref[pl.ds(r, 1)] for r in rows], axis=0)

        return gather(qkv_ref), gather(b_ref), gather(a_ref)

    def emit_out(valid, rows, out):
        out = out.astype(out_ref.dtype)
        for i in range(len(rows)):

            @pl.when(valid[i])
            def _(i=i):
                out_ref[pl.ds(rows[i], 1)] = out[i : i + 1, 0]

    _ring(
        meta_ref,
        states_ref,
        weights_ref,
        rec_slots,
        conv_slots,
        sems,
        cfg=cfg,
        num_groups=num_groups,
        gather_rows=gather_rows,
        emit_out=emit_out,
        init=init,
    )


def _gated_quant_kernel(
    meta_ref,
    proj_ref,  # [N, dim + n_v * d_v] act dtype: qkv then z
    ba_ref,  # [N, 2 * n_v] act dtype: b then a
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    norm_weight_ref,  # [1, d_v] f32
    xq_ref,  # [N, n_v * d_v] fp8
    xs_ref,  # [N] f32
    states_out_ref,
    rec_slots,
    conv_slots,
    sems,
    act_cols,  # [dim // lanes + 2, N, lanes] f32: qkv column tiles, then b, a
    out_cols,  # [n_v, N, d_v] f32
    *,
    cfg: config.GDNConfig,
    num_groups: int,
    eps: float,
    row_block: int,
):
    """`_kernel` with the output projection's input prepared in place.

    Reads qkv, z, b and a straight from the input projections and returns
    `quantize_tensor(gated_rms_norm(out, z), fp8)` per row, so the bf16
    output, z and its relayout never leave VMEM.
    """
    del states_out_ref  # Aliased to states_ref.
    lanes = cfg.num_lanes
    num_cols = cfg.dim_size // lanes
    n_v = cfg.num_v_heads

    def init():
        # Column tiles of 32-bit rows load at any row offset; packed rows do not.
        for c in range(num_cols):
            act_cols[c] = proj_ref[:, c * lanes : (c + 1) * lanes].astype(jnp.float32)
        ba = ba_ref[...].astype(jnp.float32)
        pad = ((0, 0), (0, lanes - n_v))
        act_cols[num_cols] = jnp.pad(ba[:, :n_v], pad)
        act_cols[num_cols + 1] = jnp.pad(ba[:, n_v:], pad)
        out_cols[...] = jnp.zeros(out_cols.shape, out_cols.dtype)

    def gather_rows(rows):
        def col(c, r):
            return act_cols[c, pl.ds(r, 1)][None]  # [1, 1, lanes]

        qkv = jnp.concat(
            [jnp.concat([col(c, r) for c in range(num_cols)], axis=-1) for r in rows],
            axis=0,
        )
        b = jnp.concat([col(num_cols, r) for r in rows], axis=0)
        a = jnp.concat([col(num_cols + 1, r) for r in rows], axis=0)
        return qkv, b, a

    def emit_out(valid, rows, out):
        # The bf16 values the unfused path hands to the norm.
        out = out.astype(cfg.dtypes.act_out).astype(jnp.float32)
        for i in range(len(rows)):

            @pl.when(valid[i])
            def _(i=i):
                for h in range(n_v):
                    out_cols[h, pl.ds(rows[i], 1)] = out[i, 0, h : h + 1]

    def finish():
        weight = norm_weight_ref[...].astype(jnp.float32)
        dtype_max = float(jnp.finfo(xq_ref.dtype).max)
        for j in range(cfg.batch_size // row_block):
            rows = pl.ds(j * row_block, row_block)
            normed = []
            for h in range(n_v):
                x = out_cols[h, rows]
                var = jnp.mean(x * x, axis=-1, keepdims=True)
                z_off = cfg.dim_size + h * cfg.v_head_dim
                z = proj_ref[rows, pl.ds(z_off, cfg.v_head_dim)].astype(jnp.float32)
                y = x * jax.lax.rsqrt(var + eps) * weight * jax.nn.silu(z)
                normed.append(y.astype(cfg.dtypes.act_out))
            amax = functools.reduce(
                jnp.maximum,
                [jnp.max(jnp.abs(y), axis=-1, keepdims=True) for y in normed],
            ).astype(jnp.float32)
            # quantize_tensor: f32 scale, f32 quotient.
            scale = amax / dtype_max
            scale = jnp.where(scale == 0, 1.0, scale)
            xs_ref[rows] = scale.reshape(row_block)
            for h, y in enumerate(normed):
                q = jnp.clip(y.astype(jnp.float32) / scale, -dtype_max, dtype_max)
                xq_ref[rows, pl.ds(h * cfg.v_head_dim, cfg.v_head_dim)] = q.astype(
                    xq_ref.dtype
                )

    _ring(
        meta_ref,
        states_ref,
        weights_ref,
        rec_slots,
        conv_slots,
        sems,
        cfg=cfg,
        num_groups=num_groups,
        gather_rows=gather_rows,
        emit_out=emit_out,
        init=init,
        finish=finish,
    )


# VMEM a ring call keeps beyond its declared buffers, besides two copies of
# one tile's f32 states: Mosaic's spill slots and small intermediates.
_RING_VMEM_HEADROOM_BYTES = 4 << 20


def _vmem_bytes(*arrays: jax.ShapeDtypeStruct) -> int:
    """VMEM footprint of whole arrays in (sublane, 128-lane) tiles."""
    total = 0
    for a in arrays:
        itemsize = jnp.dtype(a.dtype).itemsize
        rows, cols = (1, *a.shape)[-2:]
        sublanes = 8 * 4 // itemsize
        total += (
            math.prod(a.shape[:-2])
            * pl.cdiv(rows, sublanes)
            * sublanes
            * pl.cdiv(cols, 128)
            * 128
            * itemsize
        )
    return total


def _ring_shapes(cfg: config.GDNConfig, *vmem_arrays: jax.ShapeDtypeStruct):
    """(cfg with the ring tile, num_groups, ring scratch shapes, VMEM limit).

    The VMEM limit covers the ring, `vmem_arrays` (the call's other VMEM
    operands, outputs and scratch) and a headroom, not the whole default
    budget: VMEM the call does not claim stays with XLA, which keeps the
    layer's activations and prefetched weights there across the call.
    """
    assert cfg.window_size == 1 and not cfg.is_kda
    # The step unrolls one state update per (sequence, head) of a tile.
    tile = max(1, min(cfg.seq_tile_size, cfg.DECODE_RING_UNROLL // cfg.num_v_heads))
    cfg = dataclasses.replace(cfg, tile_size=tile)
    packing = 4 // jnp.dtype(cfg.dtypes.recurrent_state).itemsize
    rec_slot = (cfg.num_v_heads, cfg.kq_head_dim // packing, cfg.v_head_dim)
    conv_slot = (cfg.prev_kernel_size, 1, cfg.dim_size)
    slot_bytes = 4 * math.prod(rec_slot) + (
        jnp.dtype(cfg.dtypes.conv_state).itemsize * math.prod(conv_slot)
    )
    vmem_limit_bytes = config.GDNConfig.get_vmem_limit_bytes()
    num_groups = min(
        cfg.DECODE_RING_GROUPS,
        max(2, vmem_limit_bytes // 2 // (slot_bytes * cfg.seq_tile_size)),
    )
    num_slots = num_groups * cfg.seq_tile_size
    scratch = (
        pltpu.VMEM((num_slots, *rec_slot), jnp.uint32),
        pltpu.VMEM((num_slots, *conv_slot), cfg.dtypes.conv_state),
        pltpu.SemaphoreType.DMA((2, num_groups)),
    )
    tile_states = cfg.seq_tile_size * math.prod(rec_slot) * 4 * packing
    claimed = (
        num_slots * slot_bytes
        + _vmem_bytes(*vmem_arrays)
        + 2 * tile_states
        + _RING_VMEM_HEADROOM_BYTES
    )
    vmem_limit_bytes = min(vmem_limit_bytes, pl.cdiv(claimed, 1 << 20) << 20)
    return cfg, num_groups, scratch, vmem_limit_bytes


def batched_decode(
    meta: jax.Array,
    qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    states,
    weights: memory_ref.WeightRefs,
    *,
    cfg: config.GDNConfig,
):
    """Runs one decode token per sequence; returns (out, states)."""
    cfg, num_groups, scratch, vmem_limit_bytes = _ring_shapes(
        cfg, qkv, b, a, cfg.get_out_shape(), *jax.tree.leaves(weights)
    )
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    state_spec = jax.tree.map(lambda _: hbm, states)
    num_states = len(jax.tree.leaves(states))
    return pl.pallas_call(
        functools.partial(_kernel, cfg=cfg, num_groups=num_groups),
        out_shape=(cfg.get_out_shape(), states),
        in_specs=(
            smem,
            vmem,
            vmem,
            vmem,
            state_spec,
            jax.tree.map(lambda _: vmem, weights),
        ),
        out_specs=(vmem, state_spec),
        scratch_shapes=scratch,
        input_output_aliases={4 + i: 1 + i for i in range(num_states)},
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=cfg.get_kernel_name() + "_ring",
        metadata=cfg.get_metadata(),
    )(meta, qkv, b, a, states, weights)


# Rows of the gated-quant output handled at once: a whole packed fp8 sublane
# tile, or a whole packed bf16 one for a 16-row batch. Batches are padded to
# a multiple of GATED_QUANT_ROW_ALIGN.
GATED_QUANT_ROW_ALIGN = 16


def gated_quant_row_block(batch_size: int) -> int:
    assert batch_size % GATED_QUANT_ROW_ALIGN == 0, batch_size
    return 32 if batch_size % 32 == 0 else GATED_QUANT_ROW_ALIGN


def gated_quant_kernel_supports(dim: int, num_v_heads: int, v_head_dim: int) -> bool:
    """Whether `batched_decode_gated_quant`'s layout takes these heads: a value
    head per lane row, b and a in one lane row, qkv in whole lane tiles."""
    num_lanes = pltpu.get_tpu_info().num_lanes
    return v_head_dim == num_lanes and num_v_heads <= num_lanes and dim % num_lanes == 0


def gated_quant_max_rows(dim: int, num_v_heads: int, v_head_dim: int) -> int:
    """The largest batch `batched_decode_gated_quant` takes.

    Its whole-batch VMEM (bf16 projections, f32 column copies of qkv/b/a and
    of the output, the fp8 result) must fit in the eighth of the VMEM limit
    `fits_in_vmem` gives the activations.
    """
    num_lanes = pltpu.get_tpu_info().num_lanes
    out_dim = num_v_heads * v_head_dim
    row_bytes = (
        2 * (dim + out_dim + 2 * num_v_heads)  # bf16 proj and ba
        + 4 * (dim + 2 * num_lanes + out_dim)  # f32 column copies
        + out_dim  # fp8 x_q
    )
    rows = config.GDNConfig.get_vmem_limit_bytes() // 8 // row_bytes
    return rows // GATED_QUANT_ROW_ALIGN * GATED_QUANT_ROW_ALIGN


def batched_decode_gated_quant(
    meta: jax.Array,
    proj: jax.Array,
    ba: jax.Array,
    states,
    weights: memory_ref.WeightRefs,
    norm_weight: jax.Array,
    *,
    cfg: config.GDNConfig,
    eps: float,
    quant_dtype: jax.typing.DTypeLike,
):
    """`batched_decode` returning the quantized gated-norm output.

    Args:
        proj: [N, dim + n_v * d_v], the qkv then z columns of the input
            projection.
        ba: [N, 2 * n_v], b then a.
        norm_weight: [d_v] f32, the gated RMSNorm's weight (per value head).

    Returns:
        (x_q [N, n_v * d_v] quant_dtype, x_scale [N] f32, states), with
        x_q * x_scale the per-row quantization of
        `(rms_norm(out) * norm_weight * silu(z)).astype(act_out)` as
        `quantize_tensor` computes it.
    """
    row_block = gated_quant_row_block(cfg.batch_size)
    assert gated_quant_kernel_supports(cfg.dim_size, cfg.num_v_heads, cfg.v_head_dim)
    n = cfg.batch_size
    out_dim = cfg.num_v_heads * cfg.v_head_dim
    act_cols_shape = (cfg.dim_size // cfg.num_lanes + 2, n, cfg.num_lanes)
    out_cols_shape = (cfg.num_v_heads, n, cfg.v_head_dim)
    f32 = jnp.float32
    cfg, num_groups, scratch, vmem_limit_bytes = _ring_shapes(
        cfg,
        proj,
        ba,
        norm_weight.reshape(1, -1),
        *jax.tree.leaves(weights),
        jax.ShapeDtypeStruct((n, out_dim), quant_dtype),
        jax.ShapeDtypeStruct((n,), f32),
        jax.ShapeDtypeStruct(act_cols_shape, f32),
        jax.ShapeDtypeStruct(out_cols_shape, f32),
    )
    act_cols = pltpu.VMEM(act_cols_shape, f32)
    out_cols = pltpu.VMEM(out_cols_shape, f32)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    state_spec = jax.tree.map(lambda _: hbm, states)
    num_states = len(jax.tree.leaves(states))
    x_q, x_scale, states = pl.pallas_call(
        functools.partial(
            _gated_quant_kernel,
            cfg=cfg,
            num_groups=num_groups,
            eps=eps,
            row_block=row_block,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((n, out_dim), quant_dtype),
            jax.ShapeDtypeStruct((n,), jnp.float32),
            states,
        ),
        in_specs=(
            smem,
            vmem,
            vmem,
            state_spec,
            jax.tree.map(lambda _: vmem, weights),
            vmem,
        ),
        out_specs=(vmem, vmem, state_spec),
        scratch_shapes=(*scratch, act_cols, out_cols),
        input_output_aliases={3 + i: 2 + i for i in range(num_states)},
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=cfg.get_kernel_name() + "_ring_gnq",
        metadata=cfg.get_metadata(),
    )(meta, proj, ba, states, weights, norm_weight.reshape(1, -1))
    return x_q, x_scale, states
