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

"""Single-token KDA decode that streams per-sequence states through a VMEM ring.

The ring holds `num_groups` tiles of `seq_tile_size` sequences. A tile's states
are read into its slots, updated in place and written back from the same slots,
so the reads of the next `num_groups - 1` tiles and the writes of finished ones
stay in flight while one tile computes. Decode is bound by this state stream.

When the step also carries prefill sequences, the same kernel runs the PER_SEQ
pipeline after its decode rows (`PerSeqPhase`), so a decode-only step launches
one kernel per layer and no empty PER_SEQ call.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import compute_conv1d, compute_kda, config, memory_ref

# Packed SMEM metadata rows, each `max_seqs` long, after the leading count.
_READ_IDX, _WRITE_IDX, _ROW, _R_SIZE, _HAS_INIT = range(5)
_NUM_ROWS = 5


def pack_metadata(
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    read_offsets: jax.Array,
    ckpt_indices: jax.Array,
    end_seq: jax.Array,
) -> jax.Array:
    """[num_seqs, then one `max_seqs`-long row per field above].

    `ckpt_indices` holds each sequence's state block (`state_indices` when
    there is no speculative decoding).
    """
    max_seqs = seq_lens.size
    all_seqs = jnp.arange(max_seqs)
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    valid = all_seqs < end_seq
    rows = [None] * _NUM_ROWS
    # Same blocks as `_GranuleStateRef._ckpt_state_idx` with one checkpoint.
    rows[_READ_IDX] = ckpt_indices[all_seqs, read_offsets]
    rows[_WRITE_IDX] = ckpt_indices[:, 0]
    rows[_ROW] = query_start_loc[:-1]
    rows[_R_SIZE] = jnp.where(valid, query_lens, 0)
    rows[_HAS_INIT] = (seq_lens - query_lens) > 0
    return jnp.concat(
        [jnp.reshape(end_seq, (1,))] + [r.astype(jnp.int32) for r in rows]
    ).astype(jnp.int32)


@dataclasses.dataclass(frozen=True)
class PerSeqPhase:
    """The PER_SEQ pipeline the ring kernel runs after its decode rows.

    `kernel` is the pipelined kernel's body (`wrapper.outer_kernel` bound to
    the PER_SEQ config) and `metadata` its SMEM metadata. It runs only when
    the step has PER_SEQ tiles, so a decode-only step launches one kernel.
    """

    kernel: Callable[..., None]
    metadata: memory_ref.MetadataRef
    scratch: dict[str, Any]


def fits_in_vmem(cfg: config.GDNConfig) -> bool:
    """Whether the batch's activations, kept whole in VMEM, fit beside the ring.

    VMEM budget of one call: the ring takes up to half the limit
    (`batched_decode`; at least 2 tiles, which only a state far larger than
    GLM-5.3-Flash's 548 KiB per sequence could push past it), qkv/b/a and the
    output block up to an eighth (here), which leaves 3/8 for the conv/KDA
    weights, one tile's compute intermediates and, in a decode-shaped
    program, the PER_SEQ phase's double-buffered windows. Larger buckets
    (mixed prefill steps) keep the pipelined kernel, which streams rows from
    HBM.
    """
    row_bytes = (
        jnp.dtype(cfg.dtypes.act_in).itemsize
        * (cfg.dim_size + cfg.aligned_num_v_heads + cfg.aligned_gate_dim)
        + jnp.dtype(cfg.dtypes.act_out).itemsize * cfg.v_dim_size
    )
    return cfg.batch_size * row_bytes <= config.GDNConfig.get_vmem_limit_bytes() // 8


def _kernel(
    meta_ref,
    qkv_ref,  # [N, 1, dim] f32
    b_ref,  # [N, 1, aligned_n_v] f32
    a_ref,  # [N, 1, aligned_gate_dim] f32
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    out_ref,  # [N, n_v, d_v]
    states_out_ref,
    rec_slots,  # [R * T, n_v, d_k // packing, d_v] uint32
    conv_slots,  # [R * T, prev_kernel_size, 1, dim] conv dtype
    sems,  # DMA [2, R]: reads, writes of each group
    *,
    cfg: config.GDNConfig,
    num_groups: int,
):
    del states_out_ref  # Aliased to states_ref.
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
            def _(*, s=s, i=i):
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

    out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)
    a_log = weights_ref.gdn.a_log[...]
    dt_bias = weights_ref.gdn.dt_bias[...]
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

        def gather(ref):
            return jnp.concat([ref[pl.ds(r, 1)] for r in rows], axis=0)

        prev_conv = jnp.concat(
            [
                jnp.where(
                    has_init[i],
                    conv_slots[pl.ds(base + i, 1)].astype(jnp.float32),
                    0,
                )
                for i in range(tile)
            ],
            axis=0,
        )
        lhs = jnp.concat([prev_conv, gather(qkv_ref)[:, None]], axis=1)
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

        out = compute_kda.recurrent_kda_decode(
            real_sizes=real_sizes,
            q_compact=heads(qkv_out, cfg.num_kq_heads, cfg.kq_head_dim, 0),
            k_compact=heads(qkv_out, cfg.num_kq_heads, cfg.kq_head_dim, k_off),
            v_compact=heads(qkv_out, cfg.num_v_heads, cfg.v_head_dim, 2 * k_off),
            b_compact=gather(b_ref)[:, None, None],
            a_compact=heads(
                gather(a_ref)[:, None], cfg.num_v_heads, cfg.kq_head_dim, 0
            ),
            load_state=load_state,
            store_state=store_state,
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=cfg,
        )
        out = out.astype(out_ref.dtype)
        for i in range(tile):
            # Like the pipelined kernel, a sequence with no token writes no row.
            @pl.when(r_sizes[i] > 0)
            def _(*, i=i):
                out_ref[pl.ds(rows[i], 1)] = out[i : i + 1, 0]

        writes(t, lambda c: c.start())

        # Refill the previous group once its writes are done.
        prev = t - 1
        nxt = prev + num_groups

        @pl.when(jnp.logical_and(prev >= 0, nxt < num_tiles))
        def _():
            writes(prev, lambda c: c.wait())
            reads(nxt, lambda c: c.start())

    loop(0, num_tiles, body)

    # Writes of the last `num_groups` tiles were never waited in the loop.
    loop(
        jnp.maximum(num_tiles - num_groups, 0),
        num_tiles,
        lambda t: writes(t, lambda c: c.wait()),
    )


def _kernel_with_per_seq(
    meta_ref,
    qkv_ref,
    b_ref,
    a_ref,
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    per_seq_meta: memory_ref.MetadataRef,
    out_hbm,  # [N, n_v, d_v]
    states_out_ref,
    rec_slots,
    conv_slots,
    sems,
    out_vmem,  # [N, n_v, d_v]
    carry_conv_scratch_ref,
    carry_recurrent_scratch_ref,
    *,
    cfg: config.GDNConfig,
    num_groups: int,
    per_seq_kernel: Callable[..., None],
):
    _kernel(
        meta_ref,
        qkv_ref,
        b_ref,
        a_ref,
        states_ref,
        weights_ref,
        out_vmem,
        states_out_ref,
        rec_slots,
        conv_slots,
        sems,
        cfg=cfg,
        num_groups=num_groups,
    )
    # The decode rows (zeros elsewhere) land first; PER_SEQ then writes the
    # prefill rows over them.
    pltpu.sync_copy(out_vmem, out_hbm)

    @pl.when(per_seq_meta.num_tiles[...] > 0)
    def _():
        per_seq_kernel(
            per_seq_meta,
            qkv_ref,
            b_ref,
            a_ref,
            states_ref,
            None,
            weights_ref,
            out_hbm,
            states_out_ref,
            carry_conv_scratch_ref,
            carry_recurrent_scratch_ref,
        )


def batched_decode(
    meta: jax.Array,
    qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    states,
    weights: memory_ref.WeightRefs,
    *,
    cfg: config.GDNConfig,
    per_seq: PerSeqPhase | None = None,
):
    """Runs one decode token per sequence, then `per_seq`; returns (out, states)."""
    assert cfg.window_size == 1 and cfg.is_kda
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
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    state_spec = jax.tree.map(lambda _: hbm, states)
    num_states = len(jax.tree.leaves(states))
    in_specs = [
        smem,
        vmem,
        vmem,
        vmem,
        state_spec,
        jax.tree.map(lambda _: vmem, weights),
    ]
    args = [meta, qkv, b, a, states, weights]
    scratch_shapes = [
        pltpu.VMEM((num_slots, *rec_slot), jnp.uint32),
        pltpu.VMEM((num_slots, *conv_slot), cfg.dtypes.conv_state),
        pltpu.SemaphoreType.DMA((2, num_groups)),
    ]
    if per_seq is None:
        kernel = functools.partial(_kernel, cfg=cfg, num_groups=num_groups)
        out_spec = vmem
    else:
        kernel = functools.partial(
            _kernel_with_per_seq,
            cfg=cfg,
            num_groups=num_groups,
            per_seq_kernel=per_seq.kernel,
        )
        in_specs.append(jax.tree.map(lambda _: smem, per_seq.metadata))
        args.append(per_seq.metadata)
        out_spec = hbm
        scratch_shapes += [
            pltpu.VMEM(cfg.get_out_shape().shape, cfg.dtypes.act_out),
            per_seq.scratch["carry_conv_scratch_ref"],
            per_seq.scratch["carry_recurrent_scratch_ref"],
        ]
    return pl.pallas_call(
        kernel,
        out_shape=(cfg.get_out_shape(), states),
        in_specs=tuple(in_specs),
        out_specs=(out_spec, state_spec),
        scratch_shapes=tuple(scratch_shapes),
        input_output_aliases={4 + i: 1 + i for i in range(num_states)},
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=cfg.get_kernel_name() + "_ring",
        metadata=cfg.get_metadata(),
    )(*args)
