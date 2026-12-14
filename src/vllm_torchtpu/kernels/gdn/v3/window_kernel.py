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

"""Batched GDN tile body for speculative verify windows, one head at a time.

`wrapper.inner_kernel` computes a tile as whole-tile values: every sequence's
recurrent state for all heads is loaded before the scan, and all window
checkpoints are stacked into one value before the store. At window 4 and 4
value heads that keeps 64 f32 state vregs live per sequence and 256 in the
checkpoint stack, so the tile spills, and it computes every sequence slot of
the tile, including the empty slots past the tile's last sequence.

This body keeps the conv and per-token activations as whole-tile values but
runs the scan per (sequence, head) pair, under a predicate that skips empty
slots. Each pair loads its own state (16 vregs for a 128 x 128 head), runs the
window, and stores each checkpoint as soon as it exists. Heads are
independent, so the scheduler overlaps one head's MXU round trip with another's
vector work. With `fused_kq`, each token projects [k; q] against the decayed
state in one matmul and adds the rank-1 term of the output exactly,
`q . (S + k^T v) = q . S + (q . k) v`, as the single-token decode path in
`compute_gdn.recurrent_gdn` does.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import (
    compute_conv1d,
    compute_gdn,
    config,
    memory_ref,
    vmem_ldst,
)


def _window_head(
    state: jax.Array,  # [kq_head_dim, v_head_dim] f32
    q: jax.Array,  # [chunk, kq_head_dim]
    k: jax.Array,  # [chunk, kq_head_dim]
    k_t: jax.Array,  # [chunk, kq_head_dim, 1]
    v: jax.Array,  # [chunk, v_head_dim]
    gate: jax.Array,  # [chunk, 1, 1]
    beta: jax.Array,  # [chunk, 1, 1]
    store_ckpt,
    *,
    cfg: config.GDNConfig,
    fused_kq: bool,
) -> jax.Array:
    """Scans one head over the window; returns its outputs [chunk, v_head_dim]."""
    compute = cfg.dtypes.compute
    outs = []
    for c_idx in range(cfg.chunk_size):
        q_c = q[c_idx : c_idx + 1]
        k_c = k[c_idx : c_idx + 1]
        state_upd = state * gate[c_idx]
        if fused_kq:
            kq = jnp.concatenate([k_c, q_c], axis=0)
            proj = jax.lax.dot(kq, state_upd, preferred_element_type=jnp.float32)
            proj = proj.astype(compute)
            v_new = beta[c_idx] * (v[c_idx : c_idx + 1] - proj[0:1])
            qk = jnp.sum(q_c * k_c, axis=-1, keepdims=True)
            out = proj[1:2] + qk * v_new
            state = state_upd + k_t[c_idx] * v_new
        else:
            v_upd = jax.lax.dot(k_c, state_upd, preferred_element_type=jnp.float32)
            v_new = beta[c_idx] * (v[c_idx : c_idx + 1] - v_upd.astype(compute))
            state = state_upd + k_t[c_idx] * v_new
            out = jax.lax.dot(q_c, state, preferred_element_type=jnp.float32)
            out = out.astype(compute)
        outs.append(out)
        w_idx = c_idx - (cfg.chunk_size - cfg.window_size)
        if w_idx >= 0:
            store_ckpt(w_idx, state)
    return jnp.concatenate(outs, axis=0)


def inner_kernel(
    # Inputs.
    qkv_slot_ref: jax.Ref,  # [seq, chunk, 1, dim_size]
    b_slot_ref: jax.Ref,  # [seq, chunk, 1, aligned_num_v_heads]
    a_slot_ref: jax.Ref,  # [seq, chunk, 1, aligned_num_v_heads]
    conv_state_in_slot_ref: jax.Ref,  # [seq, 1, prev_kernel_size, 1, dim_size]
    recurrent_in_slot_ref: jax.Ref,  # [seq, 1, num_v_heads, kq // pack, v_head]
    # Outputs.
    out_slot_ref: jax.Ref,  # [seq, chunk, num_v_heads, v_head]
    conv_state_out_slot_ref: jax.Ref,  # [seq, window, prev_kernel_size, 1, dim]
    recurrent_out_slot_ref: jax.Ref,  # [seq, window, num_v_heads, kq // pack, v]
    # Scratches.
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Ref | None,
    carry_recurrent_scratch_ref: jax.Ref | None,
    *,
    cfg: config.GDNConfig,
    fused_kq: bool = True,
):
    """Computes one BATCHED tile of verify windows, head by head."""
    assert cfg.mode == config.GDNMode.BATCHED and cfg.use_recurrent
    assert not cfg.is_kda
    assert carry_conv_scratch_ref is None and carry_recurrent_scratch_ref is None
    p_id = pl.program_id(0)
    compute = cfg.dtypes.compute
    rec_dtype = cfg.dtypes.recurrent_state

    real_size_list = []
    has_init_list = []
    prev_conv_list = []
    for idx in range(cfg.seq_tile_size):
        s_idx = metadata_ref.p_id_to_s_idx[p_id, idx]
        has_init = metadata_ref.s_idx_has_initial_state[s_idx]
        prev_conv = conv_state_in_slot_ref[idx, 0].astype(jnp.float32)
        prev_conv_list.append(jnp.where(has_init, prev_conv, 0))
        real_size_list.append(metadata_ref.p_id_to_r_size[p_id, idx])
        has_init_list.append(has_init)
    real_sizes = jnp.stack(real_size_list)

    # Conv1D and the per-token activations stay whole-tile values, as in
    # `wrapper.inner_kernel` and `compute_gdn.recurrent_gdn`.
    qkv_in_compact = qkv_slot_ref[...].astype(jnp.float32)
    qkv_in_compact = jnp.concat([jnp.stack(prev_conv_list), qkv_in_compact], axis=1)
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    conv_bias = None
    if weights_ref.conv.bias is not None:
        conv_bias = weights_ref.conv.bias[...].astype(jnp.float32)
    qkv_out_compact, new_conv_state = compute_conv1d.causal_conv1d(
        real_sizes=real_sizes,
        lhs=qkv_in_compact,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        cfg=cfg,
    )
    conv_state_out_slot_ref[...] = new_conv_state.astype(conv_state_out_slot_ref.dtype)
    qkv_out_compact = jax.nn.silu(qkv_out_compact)

    padding_size = cfg.aligned_num_v_heads - cfg.num_v_heads
    a_log = jnp.pad(weights_ref.gdn.a_log[...], ((0, padding_size)))
    dt_bias = jnp.pad(weights_ref.gdn.dt_bias[...], ((0, padding_size)))
    q_c, k_c, v_c, b_c, a_c = vmem_ldst.load_activation_as_compact(
        qkv_vreg=qkv_out_compact,
        qkv_vmem_ref=qkv_slot_ref,
        b_vmem_ref=b_slot_ref,
        a_vmem_ref=a_slot_ref,
        cfgs=cfg,
    )

    mask_dtype = compute_gdn.get_mask_dtype(compute)
    iota = jax.lax.broadcasted_iota(
        mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
    )
    mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)
    q_c = jnp.where(mask, q_c.astype(compute), 0)
    k_c = jnp.where(mask, k_c.astype(compute), 0)
    v_c = jnp.where(mask, v_c.astype(compute), 0)
    b_c = b_c.astype(compute)
    a_c = a_c.astype(compute)
    a_log = a_log.reshape(1, 1, 1, 1, -1).astype(compute)
    dt_bias = dt_bias.reshape(1, 1, 1, 1, -1).astype(compute)
    q_c = compute_gdn.l2_norm(q_c) * (cfg.kq_head_dim**-0.5)
    k_c = compute_gdn.l2_norm(k_c)
    k_t = compute_gdn.fused_transpose_broadcast(k_c, src_dim=4, dst_dim=3)
    beta = jnp.where(mask, jax.nn.sigmoid(b_c), 0)
    gating_log = -jnp.exp(a_log) * jax.nn.softplus(a_c + dt_bias)
    gate = jnp.exp(jnp.where(mask, gating_log, 0))
    beta = compute_gdn.fused_transpose_broadcast(beta, src_dim=4, dst_dim=1)
    beta = beta[:, : cfg.num_v_heads]
    gate = compute_gdn.fused_transpose_broadcast(gate, src_dim=4, dst_dim=1)
    gate = gate[:, : cfg.num_v_heads]

    for idx in range(cfg.seq_tile_size):

        @pl.when(real_size_list[idx] > 0)
        def _(idx=idx):
            head_outs = []
            for h in range(cfg.num_v_heads):
                kq_h = h // cfg.v_per_kq_head
                state = pltpu.bitcast(recurrent_in_slot_ref[idx, 0, h], rec_dtype)
                state = jnp.where(has_init_list[idx], state.astype(jnp.float32), 0)

                def store_ckpt(w_idx, st, idx=idx, h=h):
                    recurrent_out_slot_ref[idx, w_idx, h] = pltpu.bitcast(
                        st.astype(rec_dtype), jnp.uint32
                    )

                head_outs.append(
                    _window_head(
                        state,
                        q_c[idx, kq_h, :, 0],
                        k_c[idx, kq_h, :, 0],
                        k_t[idx, kq_h],
                        v_c[idx, h, :, 0],
                        gate[idx, h],
                        beta[idx, h],
                        store_ckpt,
                        cfg=cfg,
                        fused_kq=fused_kq,
                    )
                )
            out = jnp.stack(head_outs, axis=1)  # [chunk, num_v_heads, v_head]
            out_slot_ref[idx] = out.astype(out_slot_ref.dtype)
