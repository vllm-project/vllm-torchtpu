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
"""Single-token GDN decode: one kernel invocation streaming per-sequence states.

The BATCHED path's emit_pipeline pays a fixed cost per tile of sequences and
leaves the first tile's state read and the last tile's write unoverlapped.
Here the decode sequences' states stream through VMEM rings in small groups:
each group's read is issued `ring_depths` groups ahead and its write-back
starts as soon as the group is computed, while the activations and the output
stay whole VMEM blocks. The per-element arithmetic is the BATCHED path's.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import compute_conv1d, compute_gdn, config, memory_ref

# Sequences per DMA burst (one semaphore, one wait).
GROUP_SIZE = 2
# (bursts read ahead, bursts whose write-back may still be in flight), deepest
# first: the first that fits the VMEM budget is used. The state stream is
# DMA-bound, and more bursts in flight keep it closer to HBM bandwidth.
RING_DEPTHS = ((8, 4), (6, 3), (3, 3))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class DecodeMetadata:
    """Per-sequence scalars (SMEM), indexed by decode sequence.

    The per-sequence arrays are padded to whole groups with inactive entries.
    """

    num_seqs: jax.Array  # [1]: decode sequences, distribution[0]
    row: jax.Array  # [padded_seqs]: batch row of the sequence's token
    # Decode sequences with a query token: the others keep their state block
    # and output row, as on the tiled path.
    active: jax.Array  # [padded_seqs]
    # Active and with an initial state; the others start from zeros.
    reads_state: jax.Array  # [padded_seqs]
    read_block: jax.Array  # [padded_seqs]: state block read
    write_block: jax.Array  # [padded_seqs]: state block written


def vmem_bytes(cfg: config.GDNConfig, depth: int, write_slots: int) -> int:
    """VMEM of `decode_kernel`'s whole-batch blocks and state rings."""
    num_sublanes = pltpu.get_tpu_info().num_sublanes

    def nbytes(dtype) -> int:
        return jnp.dtype(dtype).itemsize

    def padded_rows(rows: int, dtype) -> int:
        tile = num_sublanes * 4 // nbytes(dtype)
        return pl.cdiv(rows, tile) * tile

    lanes = cfg.num_lanes
    dim = pl.cdiv(cfg.dim_size, lanes) * lanes
    act_in, act_out = cfg.dtypes.act_in, cfg.dtypes.act_out
    # The unit second-minor axis of [batch, 1, width] pads to a whole tile.
    activations = (
        cfg.batch_size
        * padded_rows(1, act_in)
        * (dim + 2 * cfg.aligned_num_v_heads)
        * nbytes(act_in)
    )
    out = (
        cfg.batch_size
        * padded_rows(cfg.num_v_heads, act_out)
        * cfg.v_head_dim
        * nbytes(act_out)
    )
    conv_slot = (
        cfg.prev_kernel_size
        * padded_rows(1, cfg.dtypes.conv_state)
        * dim
        * nbytes(cfg.dtypes.conv_state)
    )
    rec_slot = cfg.v_dim_size * cfg.kq_head_dim * nbytes(cfg.dtypes.recurrent_state)
    slots = (depth + 1 + write_slots) * GROUP_SIZE
    return activations + out + slots * (conv_slot + rec_slot)


def ring_depths(cfg: config.GDNConfig) -> tuple[int, int] | None:
    """The deepest `RING_DEPTHS` entry whose rings fit half the VMEM limit."""
    budget = config.GDNConfig.get_vmem_limit_bytes(1) // 2
    for depth, write_slots in RING_DEPTHS:
        if vmem_bytes(cfg, depth, write_slots) <= budget:
            return depth, write_slots
    return None


def supports(cfg: config.GDNConfig) -> bool:
    """Whether `call_decode_kernel` serves this BATCHED call.

    The activations stay whole in VMEM, so a large token bucket (a mixed
    prefill + decode step) keeps the tiled path.
    """
    return (
        cfg.window_size == 1
        and not cfg.is_kda
        and jnp.dtype(cfg.dtypes.recurrent_state) == jnp.float32
        and ring_depths(cfg) is not None
    )


def compute_decode_metadata(
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    read_offsets: jax.Array,
    end_seq: jax.Array,
    ckpt_indices: jax.Array,
) -> DecodeMetadata:
    """Same sequence -> row/state mapping as `metadata.compute_batched_seq_metadata`."""
    max_seqs = seq_lens.size
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    active = jnp.logical_and(jnp.arange(max_seqs) < end_seq, query_lens > 0)
    reads_state = jnp.logical_and(active, (seq_lens - query_lens) > 0)
    read_block = jnp.take_along_axis(ckpt_indices, read_offsets[:, None], axis=1)

    def padded(x: jax.Array) -> jax.Array:
        pad = pl.cdiv(max_seqs, GROUP_SIZE) * GROUP_SIZE - max_seqs
        return jnp.pad(x.astype(jnp.int32), (0, pad))

    return DecodeMetadata(
        num_seqs=jnp.reshape(end_seq, (1,)).astype(jnp.int32),
        row=padded(query_start_loc[:-1]),
        active=padded(active),
        reads_state=padded(reads_state),
        read_block=padded(read_block[:, 0]),
        write_block=padded(ckpt_indices[:, 0]),
    )


def _state_copy(hbm_ref, ring_ref, row, block, offset, cfg, sem, *, to_hbm):
    """Descriptor moving one state region between pool `block` and ring `row`."""
    width = memory_ref.state_granule_width(hbm_ref, cfg.is_shared)
    ring = memory_ref.granule_view(ring_ref, ring_ref.shape[:2], width)
    hbm = memory_ref.granule_view(hbm_ref, hbm_ref.shape[:1], width)
    num_granules = ring.shape[2]
    vmem = ring.at[row, pl.ds(0, 1)]
    pool = hbm.at[pl.ds(block, 1), pl.ds(offset, num_granules)]
    if to_hbm:
        return pltpu.make_async_copy(vmem, pool, sem)
    return pltpu.make_async_copy(pool, vmem, sem)


def decode_kernel(
    meta: DecodeMetadata,
    qkv_ref: jax.Ref,  # [batch, 1, dim] act_in
    b_ref: jax.Ref,  # [batch, 1, aligned_n_v] act_in
    a_ref: jax.Ref,  # [batch, 1, aligned_n_v] act_in
    states_ref,
    weights_ref: memory_ref.WeightRefs,
    out_ref: jax.Ref,  # [batch, n_v, d_v]
    states_out_ref,
    conv_in: jax.Ref,  # [(depth + 1) * group, 1, prev_kernel, 1, dim]
    rec_in: jax.Ref,  # [(depth + 1) * group, 1, n_v, d_k // packing, d_v] uint32
    conv_out: jax.Ref,  # [num_out * group, 1, prev_kernel, 1, dim]
    rec_out: jax.Ref,  # [num_out * group, 1, n_v, d_k // packing, d_v] uint32
    sem_in: jax.Ref,  # [depth + 1]
    sem_out: jax.Ref,  # [num_out]
    *,
    cfg: config.GDNConfig,
    depth: int,
    group: int,
):
    del states_ref  # Aliased with states_out_ref, which both reads and writes.
    if cfg.is_shared:
        conv_hbm = rec_hbm = states_out_ref
    else:
        conv_hbm, rec_hbm = states_out_ref
    num_in, num_out = conv_in.shape[0] // group, conv_out.shape[0] // group
    seq_cfg = dataclasses.replace(cfg, tile_size=1)
    n = meta.num_seqs[0]
    num_groups = pl.cdiv(n, group)

    # Group g holds sequences [g * group, (g + 1) * group); their states sit in
    # ring rows [slot * group, (slot + 1) * group) and share one semaphore.
    def group_dmas(g, ring_in: bool, op: str):
        num_slots = num_in if ring_in else num_out
        slot = g % num_slots
        sem = (sem_in if ring_in else sem_out).at[slot]
        conv_ring, rec_ring = (conv_in, rec_in) if ring_in else (conv_out, rec_out)
        for i in range(group):
            s = g * group + i

            @pl.when((meta.reads_state if ring_in else meta.active)[s] > 0)
            def _(*, s=s, i=i):
                block = (meta.read_block if ring_in else meta.write_block)[s]
                row = slot * group + i
                for hbm, ring, offset in (
                    (conv_hbm, conv_ring, cfg.conv_hbm_offset),
                    (rec_hbm, rec_ring, cfg.recurrent_hbm_offset),
                ):
                    copy = _state_copy(
                        hbm, ring, row, block, offset, cfg, sem, to_hbm=not ring_in
                    )
                    getattr(copy, op)()

    for g in range(depth):

        @pl.when(g < num_groups)
        def _(*, g=g):
            group_dmas(g, True, "start")

    out_ref[...] = jnp.zeros(out_ref.shape, out_ref.dtype)
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)
    padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))[None]
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))[None]
    k_offset = cfg.kq_dim_size
    v_offset = 2 * k_offset

    def compute_seq(s, ring_in, ring_out):
        """Sequence s's new states into its write slot; returns (row, output)."""
        row = jnp.minimum(meta.row[s], out_ref.shape[0] - 1)
        has_init = meta.reads_state[s] > 0
        prev_conv = jnp.where(has_init, conv_in[ring_in, 0].astype(jnp.float32), 0)
        lhs = jnp.concat([prev_conv, qkv_ref[row][None]], axis=0)[None]
        qkv_conv, new_conv_state = compute_conv1d.causal_conv1d(
            real_sizes=jnp.ones((1,), jnp.int32),
            lhs=lhs,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            cfg=seq_cfg,
        )
        conv_out[ring_out] = new_conv_state[0].astype(conv_out.dtype)
        x = jax.nn.silu(qkv_conv)[0, 0]  # [1, dim]

        def heads(offset, num, size):
            # Heads on sublanes: [num, size].
            return jnp.concatenate(
                [x[:, offset + i * size : offset + (i + 1) * size] for i in range(num)],
                axis=0,
            )

        out = compute_gdn.recurrent_gdn_decode_seq(
            has_init=has_init,
            q=heads(0, cfg.num_kq_heads, cfg.kq_head_dim),
            k=heads(k_offset, cfg.num_kq_heads, cfg.kq_head_dim),
            v=heads(v_offset, cfg.num_v_heads, cfg.v_head_dim),
            b=b_ref[row],
            a=a_ref[row],
            recurrent_in_ref=rec_in.at[ring_in, 0],
            recurrent_out_ref=rec_out.at[ring_out, 0],
            a_log=a_log,
            dt_bias=dt_bias,
            cfg=seq_cfg,
        )
        return row, out.astype(out_ref.dtype)

    def body(g, carry):
        @pl.when(g + depth < num_groups)
        def _():
            group_dmas(g + depth, True, "start")

        group_dmas(g, True, "wait")

        @pl.when(g >= num_out)
        def _():
            group_dmas(g - num_out, False, "wait")

        # One block for the whole group, so the sequences' independent
        # dependency chains interleave. An inactive sequence computes on a
        # stale ring slot that is never written back, and stores no output.
        results = [
            compute_seq(
                g * group + i, (g % num_in) * group + i, (g % num_out) * group + i
            )
            for i in range(group)
        ]
        for i, (row, out) in enumerate(results):

            @pl.when(meta.active[g * group + i] > 0)
            def _(*, row=row, out=out):
                out_ref[row] = out

        group_dmas(g, False, "start")
        return carry

    jax.lax.fori_loop(0, num_groups, body, None)

    for k in range(num_out):

        @pl.when(num_groups - num_out + k >= 0)
        def _(*, k=k):
            group_dmas(num_groups - num_out + k, False, "wait")


def call_decode_kernel(
    qkv: jax.Array,  # [batch, 1, dim] act_in
    b: jax.Array,  # [batch, 1, aligned_n_v] act_in
    a: jax.Array,  # [batch, 1, aligned_n_v] act_in
    states,
    weights: memory_ref.WeightRefs,
    meta: DecodeMetadata,
    cfg: config.GDNConfig,
):
    """Runs `decode_kernel`; returns (out [batch, n_v, d_v], states)."""
    assert cfg.mode == config.GDNMode.BATCHED and supports(cfg)
    group = GROUP_SIZE
    depth, num_out = ring_depths(cfg)
    packing = 4 // jnp.dtype(cfg.dtypes.recurrent_state).itemsize
    conv_shape = (1, cfg.prev_kernel_size, 1, cfg.dim_size)
    rec_shape = (1, cfg.num_v_heads, cfg.kq_head_dim // packing, cfg.v_head_dim)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    state_spec = jax.tree.map(lambda _: hbm, states)
    num_states = len(jax.tree.leaves(states))
    state_pos = len(jax.tree.leaves(meta)) + 3
    return pl.pallas_call(
        functools.partial(decode_kernel, cfg=cfg, depth=depth, group=group),
        out_shape=(
            jax.ShapeDtypeStruct(
                (cfg.batch_size, cfg.num_v_heads, cfg.v_head_dim), cfg.dtypes.act_out
            ),
            states,
        ),
        in_specs=(
            jax.tree.map(lambda _: smem, meta),
            vmem,
            vmem,
            vmem,
            state_spec,
            jax.tree.map(lambda _: vmem, weights),
        ),
        out_specs=(vmem, state_spec),
        scratch_shapes=[
            pltpu.VMEM(((depth + 1) * group, *conv_shape), cfg.dtypes.conv_state),
            pltpu.VMEM(((depth + 1) * group, *rec_shape), jnp.uint32),
            pltpu.VMEM((num_out * group, *conv_shape), cfg.dtypes.conv_state),
            pltpu.VMEM((num_out * group, *rec_shape), jnp.uint32),
            pltpu.SemaphoreType.DMA((depth + 1,)),
            pltpu.SemaphoreType.DMA((num_out,)),
        ],
        input_output_aliases={state_pos + i: 1 + i for i in range(num_states)},
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=config.GDNConfig.get_vmem_limit_bytes(1),
        ),
        name=f"fused_conv1d_gdn_decode_g{group}_d{depth}",
        metadata=cfg.get_metadata(),
    )(meta, qkv, b, a, states, weights)
