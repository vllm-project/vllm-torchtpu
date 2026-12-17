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

"""GDN/KDA verify-window recurrence, one window position and value head at a time.

Ported and extended for GDN and KDA from
[vllm-torchtpu#2821](https://github.com/vllm-project/vllm-torchtpu/pull/2821).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import (
    compute_gdn,
    compute_kda,
    config,
    memory_ref,
)

# Target value-head-by-sequence work units grouped into one loop
# (runs 1 sequence at a time whenever num_v_heads >= 64).
_TARGET_GROUP_HEADS = 64
_DOT_DIMS = (((2,), (1,)), ((0,), (0,)))


@dataclass(frozen=True)
class WindowSlotRefs:
    """Slot VMEM references consumed and updated by ``window_tile.run``."""

    qkv: jax.Ref
    b: jax.Ref
    a: jax.Ref
    rec_in: jax.Ref
    out: jax.Ref
    rec_out: jax.Ref
    metadata: memory_ref.MetadataRef


@dataclass(frozen=True)
class WindowWeightArgs:
    """Decay weight arrays consumed by ``window_tile.run``."""

    a_log: jax.Array
    dt_bias: jax.Array


@dataclass(frozen=True)
class _WindowUnpacked:
    """Unpacked, masked verify-window activations and gating tensors."""

    q: jax.Array
    k: jax.Array
    v: jax.Array
    beta: jax.Array
    gating_decay: jax.Array
    qk_dot: jax.Array
    has_init_by_idx: list[jax.Array]


@dataclass(frozen=True)
class _GroupContext:
    """Per-group recurrence metadata and slice bounds."""

    unpacked: _WindowUnpacked
    group: list[tuple[int, int, int]]
    idx_range: range
    cfg: config.GDNConfig


def _l2_norm(x: jax.Array, *, is_kda: bool, eps: float = 1e-6) -> jax.Array:
    """L2-normalizes along the last axis using KDA rsqrt or GDN sqrt."""
    if not is_kda:
        return compute_gdn.l2_norm(x, eps=eps)
    x_f32 = x.astype(jnp.float32)
    inv_norm = jax.lax.rsqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_norm).astype(x.dtype)


def _compute_gating_decay(
    slot_refs: WindowSlotRefs,
    weight_args: WindowWeightArgs,
    mask: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Array:
    """Computes masked per-position decay factors for KDA or GDN."""
    compute = cfg.dtypes.compute
    if cfg.is_kda:
        kq_head_dim = cfg.kq_head_dim
        a_compact = jnp.stack(
            [
                slot_refs.a[..., h * kq_head_dim : (h + 1) * kq_head_dim]
                for h in range(cfg.num_v_heads)
            ],
            axis=1,
        )
        a_log_kda = weight_args.a_log.reshape(1, cfg.num_v_heads, 1, 1, 1).astype(
            compute
        )
        dt_bias_kda = weight_args.dt_bias.reshape(
            1, cfg.num_v_heads, 1, 1, kq_head_dim
        ).astype(compute)
        gating_log = jnp.where(
            mask,
            compute_kda.activate_gate(a_compact, a_log_kda, dt_bias_kda, cfg),
            0.0,
        )
        return jnp.exp(gating_log)[:, :, :, 0, :]

    a_compact = jnp.expand_dims(slot_refs.a[...], axis=1)
    a_log_gdn = weight_args.a_log.reshape(1, 1, 1, 1, -1).astype(compute)
    dt_bias_gdn = weight_args.dt_bias.reshape(1, 1, 1, 1, -1).astype(compute)
    gating_log = jnp.where(
        mask,
        -jnp.exp(a_log_gdn) * jax.nn.softplus(a_compact.astype(compute) + dt_bias_gdn),
        0,
    )
    return compute_gdn.fused_transpose_broadcast(
        jnp.exp(gating_log), src_dim=4, dst_dim=1
    )[:, : cfg.num_v_heads]


def _unpack_window_inputs(
    slot_refs: WindowSlotRefs,
    weight_args: WindowWeightArgs,
    cfg: config.GDNConfig,
    p_id: jax.Array,
) -> _WindowUnpacked:
    """Unpacks Q, K, V, beta, qk_dot, and gating decay across the sequence tile."""
    compute = cfg.dtypes.compute
    num_kq_heads = cfg.num_kq_heads
    kq_head_dim = cfg.kq_head_dim
    v_head_dim = cfg.v_head_dim
    k_offset = num_kq_heads * kq_head_dim
    v_offset = 2 * num_kq_heads * kq_head_dim
    is_kda = cfg.is_kda

    real_sizes_list = []
    has_init_by_idx = []
    for idx in range(cfg.seq_tile_size):
        s_idx = slot_refs.metadata.p_id_to_s_idx[p_id, idx]
        real_sizes_list.append(slot_refs.metadata.p_id_to_r_size[p_id, idx])
        has_init_by_idx.append(slot_refs.metadata.s_idx_has_initial_state[s_idx])
    real_sizes = jnp.stack(real_sizes_list, axis=0)

    q_compact = jnp.stack(
        [
            slot_refs.qkv[..., h * kq_head_dim : (h + 1) * kq_head_dim]
            for h in range(num_kq_heads)
        ],
        axis=1,
    )
    k_compact = jnp.stack(
        [
            slot_refs.qkv[
                ...,
                k_offset + h * kq_head_dim : k_offset + (h + 1) * kq_head_dim,
            ]
            for h in range(num_kq_heads)
        ],
        axis=1,
    )
    v_compact = jnp.stack(
        [
            slot_refs.qkv[
                ...,
                v_offset + h * v_head_dim : v_offset + (h + 1) * v_head_dim,
            ]
            for h in range(cfg.num_v_heads)
        ],
        axis=1,
    )
    b_compact = jnp.expand_dims(slot_refs.b[...], axis=1)

    mask_dtype = compute_gdn.get_mask_dtype(compute)
    iota = jax.lax.broadcasted_iota(
        mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
    )
    mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)

    q = _l2_norm(jnp.where(mask, q_compact.astype(compute), 0), is_kda=is_kda) * (
        kq_head_dim**-0.5
    )
    k = _l2_norm(jnp.where(mask, k_compact.astype(compute), 0), is_kda=is_kda)
    v = jnp.where(mask, v_compact.astype(compute), 0)
    qk_dot = jnp.sum(
        q.astype(jnp.float32) * k.astype(jnp.float32), axis=-1, keepdims=True
    )

    beta_raw = (
        compute_kda.activate_beta(b_compact, cfg).astype(compute)
        if is_kda
        else jax.nn.sigmoid(b_compact.astype(compute))
    )
    beta = jnp.where(mask, beta_raw, 0)
    beta = compute_gdn.fused_transpose_broadcast(beta, src_dim=4, dst_dim=1)[
        :, : cfg.num_v_heads
    ]
    gating_decay = _compute_gating_decay(slot_refs, weight_args, mask, cfg)
    return _WindowUnpacked(
        q=q,
        k=k,
        v=v,
        beta=beta,
        gating_decay=gating_decay,
        qk_dot=qk_dot,
        has_init_by_idx=has_init_by_idx,
    )


def _step_position(
    slot_refs: WindowSlotRefs,
    ctx: _GroupContext,
    states: list[jax.Array],
    pos: int,
) -> list[jax.Array]:
    """Advances recurrence by one verify position and writes out/rec_out slots."""
    unpacked = ctx.unpacked
    cfg = ctx.cfg
    compute = cfg.dtypes.compute
    state_dtype = cfg.dtypes.recurrent_state
    is_kda = cfg.is_kda

    decayed_list = []
    kq_list = []
    kq_cache: dict[tuple[int, int], jax.Array] = {}
    for state, (idx, kq_head, head) in zip(states, ctx.group, strict=True):
        decay = (
            unpacked.gating_decay[idx, head, pos, :, None]
            if is_kda
            else unpacked.gating_decay[idx, head, pos]
        )
        decayed_list.append(state * decay)
        kq_key = (idx, kq_head)
        if kq_key not in kq_cache:
            kq_cache[kq_key] = jnp.concat(
                [unpacked.k[idx, kq_head, pos], unpacked.q[idx, kq_head, pos]],
                axis=0,
            )
        kq_list.append(kq_cache[kq_key])

    kq_projs = [
        jax.lax.dot_general(
            kq_item[None],
            decayed[None],
            dimension_numbers=_DOT_DIMS,
            preferred_element_type=jnp.float32,
        )[0].astype(compute)
        for kq_item, decayed in zip(kq_list, decayed_list, strict=True)
    ]

    v_news = [
        unpacked.beta[idx, head, pos] * (unpacked.v[idx, head, pos] - kq_proj[:1])
        for kq_proj, (idx, _, head) in zip(kq_projs, ctx.group, strict=True)
    ]

    out_rows_pos: dict[int, list[jax.Array]] = {idx: [] for idx in ctx.idx_range}
    for kq_proj, v_new, (idx, kq_head, _) in zip(
        kq_projs, v_news, ctx.group, strict=True
    ):
        out_rows_pos[idx].append(
            (kq_proj[1:] + unpacked.qk_dot[idx, kq_head, pos] * v_new).astype(compute)
        )
    for idx in ctx.idx_range:
        slot_refs.out[idx, pos] = jnp.concat(out_rows_pos[idx], axis=0).astype(
            slot_refs.out.dtype
        )

    kt_cache = {
        (idx, kq_head): compute_gdn.fused_transpose_broadcast(
            unpacked.k[idx, kq_head, pos], src_dim=1, dst_dim=0
        )
        for idx, kq_head in kq_cache
    }

    next_states = [
        decayed + kt_cache[(idx, kq_head)] * v_new
        for decayed, v_new, (idx, kq_head, _) in zip(
            decayed_list, v_news, ctx.group, strict=True
        )
    ]

    for state, (idx, _, head) in zip(next_states, ctx.group, strict=True):
        slot_refs.rec_out[idx, pos, head] = pltpu.bitcast(
            state.astype(state_dtype), jnp.uint32
        )
    return next_states


def _run_sequence_group(
    slot_refs: WindowSlotRefs,
    unpacked: _WindowUnpacked,
    cfg: config.GDNConfig,
    idx_range: range,
) -> None:
    """Runs verify-window recurrence across positions for one sequence group."""
    state_dtype = cfg.dtypes.recurrent_state
    group = [
        (idx, kq_head, head)
        for idx in idx_range
        for kq_head in range(cfg.num_kq_heads)
        for head in range(
            kq_head * cfg.v_per_kq_head,
            (kq_head + 1) * cfg.v_per_kq_head,
        )
    ]
    states = [
        jnp.where(
            unpacked.has_init_by_idx[idx],
            pltpu.bitcast(slot_refs.rec_in[idx, 0, head], state_dtype).astype(
                jnp.float32
            ),
            0,
        )
        for idx, _, head in group
    ]
    ctx = _GroupContext(unpacked=unpacked, group=group, idx_range=idx_range, cfg=cfg)
    for pos in range(cfg.chunk_size):
        states = _step_position(slot_refs, ctx, states, pos)


def run(
    slot_refs: WindowSlotRefs,
    weight_args: WindowWeightArgs,
    *,
    cfg: config.GDNConfig,
    p_id: jax.Array,
) -> None:
    """Same arithmetic as recurrent_gdn / recurrent_kda, per position and head.

    Args:
        slot_refs: Slot VMEM references for inputs, outputs, and metadata.
        weight_args: Log-decay and timestep-bias weight arrays.
        cfg: GDN/KDA kernel configuration (must be ``GDNMode.BATCHED``).
        p_id: Current pipeline tile program ID.

    Raises:
        ValueError: If ``cfg.mode`` is not ``GDNMode.BATCHED``.
    """
    if cfg.mode != config.GDNMode.BATCHED:
        msg = f"window_tile requires GDNMode.BATCHED, got {cfg.mode}"
        raise ValueError(msg)

    unpacked = _unpack_window_inputs(slot_refs, weight_args, cfg, p_id)
    seqs_per_group = max(1, _TARGET_GROUP_HEADS // cfg.num_v_heads)
    for idx_start in range(0, cfg.seq_tile_size, seqs_per_group):
        idx_end = min(cfg.seq_tile_size, idx_start + seqs_per_group)
        _run_sequence_group(slot_refs, unpacked, cfg, range(idx_start, idx_end))
