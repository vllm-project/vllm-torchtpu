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
"""GDN verify-window tile, one window position and one value head at a
time.

`wrapper.inner_kernel` computes a whole tile as large arrays: the conv on
the compact [chunk, 1, dim_size] layout (one 128-lane chunk of one token
per vector register) and the recurrence on the [num_v_heads, kq_head_dim,
v_head_dim] FP32 state of every window position. Neither fits in
registers, and the recurrence's MXU weight pushes (one 128 x 128 state per
head and position) leave most of the VPU idle. This tile instead:

* keeps each token's activations dense, [dim_size / 128, 128] (one head
  per row), so the conv touches 8x fewer registers;
* reads and writes the conv state one tap (one dense [dim_size / 128, 128]
  block) at a time;
* loops over window positions: position `pos` runs the conv of token
  `pos`, writes conv checkpoint `pos`, and updates the recurrent state one
  value head at a time through a VMEM scratch, storing each head's
  checkpoint as it is produced. The heads of a position are independent,
  which hides each head's MXU round trip, and the conv and checkpoint work
  fills the slots the weight pushes leave free.

Every element sees the same operations in the same order as in
`inner_kernel` (the conv's tap sum, SiLU, per-row masks, L2 norms and
gates, the [k; q] dot with each head's decayed state, which `recurrent_gdn`
batches over heads), so outputs and every checkpoint byte are bitwise
equal.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import compute_gdn, config, memory_ref, vmem_ldst


def _dense(ref: jax.Ref, cfg: config.GDNConfig) -> jax.Ref:
    """A [..., 1, n * 128] VMEM ref as dense [rows, 128] rows."""
    return ref.reshape(-1, cfg.num_lanes)


def _load_state_head(
    rec_ref: jax.Ref, cfg: config.GDNConfig, idx: int, tile: int, head: int
) -> jax.Array:
    """One value head of recurrent state tile `tile` of a slot in FP32,
    [kq_head_dim, v_head_dim]: the values inner_kernel unpacks for it, read
    as uint32 rows from the unified pool's compact window
    (`vmem_ldst.load_compact_rows`) or from a dense one."""
    if cfg.is_shared:
        words = vmem_ldst.load_compact_rows(rec_ref.at[idx, tile, head])
    else:
        words = rec_ref[idx, tile, head]
    return pltpu.bitcast(words, cfg.dtypes.recurrent_state).astype(jnp.float32)


def _store_state_head(
    rec_ref: jax.Ref,
    cfg: config.GDNConfig,
    idx: int,
    tile: int,
    head: int,
    state: jax.Array,
) -> None:
    """Stores one value head of recurrent checkpoint `tile` of a slot,
    rounded to the state dtype and packed into uint32 words like
    inner_kernel's checkpoints, in the window's layout (`_load_state_head`)."""
    words = pltpu.bitcast(state.astype(cfg.dtypes.recurrent_state), jnp.uint32)
    if cfg.is_shared:
        vmem_ldst.store_compact_rows(rec_ref.at[idx, tile, head], words)
    else:
        rec_ref[idx, tile, head] = words


def _store_conv_ckpt(
    conv_ref: jax.Ref, cfg: config.GDNConfig, idx: int, tile: int, taps
) -> None:
    """Stores conv checkpoint `tile` of a slot from its dense FP32 taps."""
    view = _dense(conv_ref.at[idx, tile], cfg)
    view[...] = jnp.concat(taps, axis=0).astype(view.dtype)


def run(
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size] FP32 or packed tokens
    b_slot_ref: jax.Ref | None,  # [seq, chunk, 1, aligned_num_v_heads] or None
    a_slot_ref: jax.Ref | None,  # [seq, chunk, 1, aligned_num_v_heads] or None
    conv_in_ref: jax.Ref,  # [seq, 1, prev_kernel_size, 1, dim_size]
    rec_in_ref: jax.Ref,  # [seq, 1, num_v_heads, kq_head_dim // packing, v]
    # (unified pool, compact: [..., kq_head_dim // packing, v // 128, 1, 128])
    out_slot_ref: jax.Ref,  # [seq, chunk, num_v_heads, v_head_dim]
    conv_out_ref: jax.Ref,  # [seq, window, prev_kernel_size, 1, dim_size]
    rec_out_ref: jax.Ref,  # [seq, window, num_v_heads, kq_head_dim // packing, v]
    # (unified pool, compact as rec_in_ref)
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    state_ref: jax.Ref,  # [seq, num_v_heads, kq_head_dim, v_head_dim] FP32
    lhs_ref: jax.Ref,  # [seq, chunk + prev_kernel_size, dim_size / 128, 128] FP32
    conv_w_ref: jax.Ref,  # [kernel_size + 1, dim_size / 128, 128] FP32
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array,
) -> None:
    """Computes one verify-window tile (`cfg.per_head_windows`)."""
    rows = cfg.dim_size // cfg.num_lanes
    nv, nkq = cfg.num_v_heads, cfg.num_kq_heads
    ks, prev = cfg.kernel_size, cfg.prev_kernel_size
    compute = cfg.dtypes.compute
    q_scale = cfg.kq_head_dim**-0.5
    seqs = range(cfg.seq_tile_size)

    real_sizes = [metadata_ref.p_id_to_r_size[p_id, idx] for idx in seqs]
    has_initial_state = [
        metadata_ref.s_idx_has_initial_state[metadata_ref.p_id_to_s_idx[p_id, idx]]
        for idx in seqs
    ]

    # Conv inputs per sequence, dense: the previous taps (zero for a fresh
    # sequence), then the window's tokens.
    for idx in seqs:
        prev_taps = jnp.where(
            has_initial_state[idx],
            _dense(conv_in_ref.at[idx, 0], cfg)[...].astype(jnp.float32),
            0,
        )
        for tap in range(prev):
            lhs_ref[idx, tap] = prev_taps[tap * rows : (tap + 1) * rows]
        for t in range(cfg.chunk_size):
            if cfg.packed_tokens:
                token = qkv_slot_ref[idx, t, pl.ds(0, rows)]
            else:
                token = _dense(qkv_slot_ref.at[idx], cfg)[pl.ds(t * rows, rows)]
            lhs_ref[idx, prev + t] = token.astype(jnp.float32)
    for k in range(ks):
        weight = _dense(weights_ref.conv.weight.at[k], cfg)[...]
        conv_w_ref[k] = weight.astype(jnp.float32)
    if weights_ref.conv.bias is not None:
        # Mosaic reshapes no 1-D ref: the [dim_size] bias is loaded whole, as
        # in inner_kernel, and stored one dense row at a time.
        bias = weights_ref.conv.bias[...].astype(jnp.float32).reshape(1, -1)
        for row in range(rows):
            lanes = slice(row * cfg.num_lanes, (row + 1) * cfg.num_lanes)
            conv_w_ref[ks, pl.ds(row, 1)] = bias[:, lanes]

    padding_size = cfg.aligned_num_v_heads - nv
    a_log = jnp.pad(weights_ref.gdn.a_log[...], (0, padding_size)).reshape(1, -1)
    neg_a = -jnp.exp(a_log.astype(compute))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], (0, padding_size)).reshape(1, -1)
    dt_bias = dt_bias.astype(compute)
    batched_dims = (((2,), (1,)), ((0,), (0,)))

    def gate_rows(idx, t):
        # Token t's b and a rows, [1, aligned_num_v_heads] each.
        if cfg.packed_tokens:
            return (
                qkv_slot_ref[idx, t, pl.ds(rows, 1)],
                qkv_slot_ref[idx, t, pl.ds(rows + 1, 1)],
            )
        assert b_slot_ref is not None and a_slot_ref is not None
        return b_slot_ref[idx, t], a_slot_ref[idx, t]

    def head_scalar(row, head):
        # One head lane of a gate row as [1, 1], picked like
        # compute_gdn.recurrent_gdn's fused_transpose_broadcast does.
        picked = compute_gdn.fused_transpose_broadcast(
            row[:, :nv].reshape(1, 1, nv), src_dim=2, dst_dim=1
        )
        return picked[0, head : head + 1]

    def kq_dot(kq, decayed):
        # [k; q] times one head's decayed state, the slice of recurrent_gdn's
        # batched dot that belongs to the head.
        return jax.lax.dot_general(
            kq[None],
            decayed[None],
            dimension_numbers=batched_dims,
            preferred_element_type=jnp.float32,
        )[0].astype(compute)

    def position(pos):
        for idx in seqs:
            real_size = real_sizes[idx]
            valid = pos < real_size

            # compute_conv1d.causal_conv1d's tap sum, then SiLU.
            act = jnp.zeros((rows, cfg.num_lanes), jnp.float32)
            for k in range(ks):
                act += lhs_ref[idx, pos + k] * conv_w_ref[k]
            if weights_ref.conv.bias is not None:
                act += conv_w_ref[ks]
            act = jax.nn.silu(act)

            # Conv checkpoint `pos`: the inputs ending at the window's
            # position `pos`, or at the last real token if that is earlier.
            start = jnp.where(
                jnp.logical_and(real_size >= 1, real_size <= pos), real_size, pos + 1
            )
            _store_conv_ckpt(
                conv_out_ref,
                cfg,
                idx,
                pos,
                [lhs_ref[idx, start + j] for j in range(prev)],
            )

            b_row, a_row = gate_rows(idx, pos)
            beta = jnp.where(valid, jax.nn.sigmoid(b_row.astype(compute)), 0)
            gating = neg_a * jax.nn.softplus(a_row.astype(compute) + dt_bias)
            gating = jnp.exp(jnp.where(valid, gating, 0))

            out_rows = []
            for kq_head in range(nkq):
                q = jnp.where(valid, act[kq_head : kq_head + 1].astype(compute), 0)
                q = compute_gdn.l2_norm(q) * q_scale
                k_row = nkq + kq_head
                k = jnp.where(valid, act[k_row : k_row + 1].astype(compute), 0)
                k = compute_gdn.l2_norm(k)
                kq = jnp.concat([k, q], axis=0)
                qk_dot = jnp.sum(
                    q.astype(jnp.float32) * k.astype(jnp.float32),
                    axis=-1,
                    keepdims=True,
                )
                k_t = compute_gdn.fused_transpose_broadcast(k, src_dim=1, dst_dim=0)
                first_head = kq_head * cfg.v_per_kq_head
                for head in range(first_head, first_head + cfg.v_per_kq_head):
                    v_row = 2 * nkq + head
                    v = jnp.where(valid, act[v_row : v_row + 1].astype(compute), 0)
                    if pos == 0:
                        state = _load_state_head(rec_in_ref, cfg, idx, 0, head)
                        state = jnp.where(has_initial_state[idx], state, 0)
                    else:
                        state = state_ref[idx, head]
                    decayed = state * head_scalar(gating, head)
                    proj = kq_dot(kq, decayed)
                    v_new = head_scalar(beta, head) * (v - proj[0:1])
                    out_rows.append((proj[1:2] + qk_dot * v_new).astype(compute))
                    state = decayed + k_t * v_new
                    state_ref[idx, head] = state
                    _store_state_head(rec_out_ref, cfg, idx, pos, head, state)
            out_slot_ref[idx, pos] = jnp.concat(out_rows, axis=0).astype(
                out_slot_ref.dtype
            )

    for pos in range(cfg.chunk_size):
        position(pos)
