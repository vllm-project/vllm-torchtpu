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

import jax
import jax.numpy as jnp

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.gdn.v3 import config


def l2_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    norm = jnp.sqrt(jnp.sum(x * x, axis=-1, keepdims=True, dtype=x.dtype) + eps)
    return x / norm


def resolve_tri_block_size(
    cfg: config.GDNConfig, tri_block_size: int | None = None
) -> int:
    """Resolve triangular solve block size (`16` when `VLLM_TPU_GDN_PREFILL_TRI_BLOCK_16=1`)."""
    if tri_block_size is not None:
        return tri_block_size
    if (
        envs.VLLM_TPU_GDN_PREFILL_TRI_BLOCK_16
        and not cfg.is_kda
        and not cfg.use_recurrent
        and cfg.chunk_size >= 16
        and cfg.chunk_size % 16 == 0
    ):
        return 16
    return cfg.triangular_block_size


def get_mask_dtype(dtype: jnp.dtype) -> jnp.dtype:
    match jnp.dtype(dtype).itemsize:
        case 4:
            return jnp.int32
        case 2:
            return jnp.int16
        case _:
            raise ValueError(f"Unsupported dtype: {dtype}")


# NOTE: Fork of recurrent_scan_v2.py but applied various optimizations.
def invert_triangular_matrix(t: jax.Array, block_size=16) -> jax.Array:
    """Compute invert matrix of a given triauglar matrix."""

    # NOTE: if chunk_size=1, compiler will perform DCE.
    out_dtype = t.dtype
    chunk = t.shape[-1]
    block_size = min(block_size, chunk)
    if envs.VLLM_TPU_GDN_MIXED_TILE_POW2:
        # The blocked solve covers exactly num_blocks * block_size rows; a
        # remainder would be dropped and surface later as a shape error.
        assert chunk % block_size == 0, (
            f"chunk ({chunk}) must be divisible by block_size ({block_size})"
        )
    num_blocks = chunk // block_size

    def local_forward_sub(t_mat, b_mat):
        x_list = []
        for i in range(block_size):
            b_i = b_mat[:, i, :]
            if i == 0:
                x_i = b_i
            else:
                stacked_x = jnp.stack(x_list, axis=1)
                all_prev_t = t_mat[:, i, :i]
                prev_sum = jnp.sum(all_prev_t[..., None] * stacked_x, axis=1)
                x_i = b_i - prev_sum
            x_list.append(x_i)
        return jnp.stack(x_list, axis=1)

    x_blocks = []
    iota_r = jax.lax.broadcasted_iota(jnp.int32, t.shape, 1)
    iota_c = jax.lax.broadcasted_iota(jnp.int32, t.shape, 2)
    identity_mask = jnp.where(iota_r == iota_c, 1.0, 0.0)
    for i in range(num_blocks):
        start, end = i * block_size, (i + 1) * block_size
        e_block = identity_mask[:, start:end, :]

        if i == 0:
            target_b = e_block
        else:
            interaction_t = t[:, start:end, :start]
            solved_x = jnp.concatenate(x_blocks, axis=1)
            prev_sum = jax.lax.dot(
                interaction_t,
                solved_x,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            target_b = e_block - prev_sum

        # NOTE: Utilize fp32 to minimize cost of sublane rolling.
        local_t = t[:, start:end, start:end].astype(jnp.float32)
        x_block = local_forward_sub(local_t, target_b)
        x_blocks.append(x_block.astype(out_dtype))

    return jnp.concatenate(x_blocks, axis=1)


def solve_triangular_rhs(
    strict_lower: jax.Array, rhs: jax.Array, block_size: int
) -> jax.Array:
    """Solves the unit lower-triangular system (I + L) @ x = rhs in blocks."""
    out_dtype = strict_lower.dtype
    chunk = strict_lower.shape[-1]
    block_size = min(block_size, chunk)
    if envs.VLLM_TPU_GDN_MIXED_TILE_POW2:
        assert chunk % block_size == 0, (
            f"chunk ({chunk}) must be divisible by block_size ({block_size})"
        )
    num_blocks = (chunk + block_size - 1) // block_size
    rhs_f32 = rhs.astype(jnp.float32)

    def local_forward_sub(l_block: jax.Array, b_block: jax.Array) -> jax.Array:
        x = b_block
        for j in range(l_block.shape[1] - 1):
            x = x - l_block[:, :, j : j + 1] * x[:, j : j + 1, :]
        return x

    x_blocks = []
    for i in range(num_blocks):
        start = i * block_size
        end = min((i + 1) * block_size, chunk)
        target_b = rhs_f32[:, start:end, :]
        if i > 0:
            solved_x = jnp.concatenate(x_blocks, axis=1)
            prev_sum = jax.lax.dot(
                strict_lower[:, start:end, :start],
                solved_x,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            target_b = target_b - prev_sum

        l_block = strict_lower[:, start:end, start:end].astype(jnp.float32)
        x_blocks.append(local_forward_sub(l_block, target_b).astype(out_dtype))

    return jnp.concatenate(x_blocks, axis=1)


def _pack_v_head_pairs(x: jax.Array, v_per_kq_head: int) -> jax.Array:
    """Packs the two V-head halves of each KQ head group along the lane axis."""
    half_v = v_per_kq_head // 2
    group_starts = range(0, x.shape[0], v_per_kq_head)
    first_half = jnp.concat([x[s : s + half_v] for s in group_starts], axis=0)
    second_half = jnp.concat(
        [x[s + half_v : s + v_per_kq_head] for s in group_starts], axis=0
    )
    return jnp.concat([first_half, second_half], axis=-1)


def _unpack_v_head_pairs(x_pairs: jax.Array, v_per_kq_head: int) -> jax.Array:
    """Unpacks V-head pairs from the lane axis back to the head axis."""
    half_v = v_per_kq_head // 2
    first_half, second_half = jnp.split(x_pairs, 2, axis=-1)
    heads = []
    for s in range(0, x_pairs.shape[0], half_v):
        heads += [first_half[s : s + half_v], second_half[s : s + half_v]]
    return jnp.concat(heads, axis=0)


def _dot_kq_with_v_heads(
    kq_operand: jax.Array,
    v_operand: jax.Array,
    dimension_numbers: jax.lax.DotDimensionNumbers,
) -> jax.Array:
    """Contracts a per-KQ-head operand with a per-V-head operand."""
    v_per_kq_head = v_operand.shape[0] // kq_operand.shape[0]
    pair_v_heads = v_per_kq_head % 2 == 0 and v_operand.shape[-1] % 128 == 0
    kq_repeats = v_per_kq_head // 2 if pair_v_heads else v_per_kq_head
    kq_operand = jnp.repeat(kq_operand, kq_repeats, axis=0)
    if pair_v_heads:
        v_operand = _pack_v_head_pairs(v_operand, v_per_kq_head)
    out = jax.lax.dot(
        kq_operand,
        v_operand,
        dimension_numbers=dimension_numbers,
        preferred_element_type=jnp.float32,
    )
    if pair_v_heads:
        out = _unpack_v_head_pairs(out, v_per_kq_head)
    return out


def _chunk_intra_direct(
    q_large: jax.Array,
    k_large: jax.Array,
    g_cum_sum_log: jax.Array,
    g_cum_sum_log_t: jax.Array,
    beta_t: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, ...]:
    """State-independent intra-chunk prep for the direct-solve GDN path."""
    g_cum_sum_diff_log = g_cum_sum_log - g_cum_sum_log_t
    gating_map = jnp.exp(g_cum_sum_diff_log)
    gating_backward = jnp.exp(-g_cum_sum_diff_log[..., -1:])
    gating_forward = jnp.exp(g_cum_sum_log)
    gating_last = gating_forward[:, -1:]

    mask_dtype = get_mask_dtype(cfg.dtypes.compute)
    iota_r = jax.lax.broadcasted_iota(mask_dtype, gating_map.shape, 1)
    iota_c = jax.lax.broadcasted_iota(mask_dtype, gating_map.shape, 2)
    strictly_lower_mask = iota_r > iota_c
    lower_mask = iota_r >= iota_c
    gating_map_masked = jnp.where(strictly_lower_mask, gating_map, 0)

    k_k_t = jax.lax.dot(
        k_large,
        k_large,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    ).astype(cfg.dtypes.compute)

    beta_k_k_t = jnp.repeat(k_k_t, cfg.v_per_kq_head, axis=0) * beta_t
    gating_beta_k_k_t = gating_map_masked * beta_k_k_t

    out_qk = jax.lax.dot(
        q_large,
        k_large,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    ).astype(cfg.dtypes.compute)
    out_qk = jnp.repeat(out_qk, cfg.v_per_kq_head, axis=0)
    out_qk *= gating_map
    out_qk = jnp.where(lower_mask, out_qk, 0)

    return gating_beta_k_k_t, gating_forward, gating_backward, gating_last, out_qk


def _chunk_inter_direct(
    q_large: jax.Array,
    k_large: jax.Array,
    v_large: jax.Array,
    beta_large: jax.Array,
    gating_beta_k_k_t: jax.Array,
    gating_forward: jax.Array,
    gating_backward: jax.Array,
    gating_last: jax.Array,
    out_qk: jax.Array,
    state_prev: jax.Array,
    cfg: config.GDNConfig,
    tri_block_size: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """State-dependent part of one chunk using direct triangular solve."""
    merged_kq = jnp.concat([k_large, q_large], axis=1)
    kq_state = _dot_kq_with_v_heads(merged_kq, state_prev, (((2,), (1,)), ((0,), (0,))))
    k_state, q_state = jnp.split(kq_state, 2, axis=1)
    out_updated = q_state * gating_forward

    v_diff = v_large - k_state * gating_forward
    u_ws = (
        solve_triangular_rhs(
            gating_beta_k_k_t,
            v_diff,
            block_size=resolve_tri_block_size(cfg, tri_block_size),
        )
        * beta_large
    )

    u_ws_gated = u_ws * gating_backward
    state_new = _dot_kq_with_v_heads(k_large, u_ws_gated, (((1,), (1,)), ((0,), (0,))))
    state_updated = state_prev * gating_last
    state = state_updated + state_new

    out_new = jax.lax.dot(
        out_qk,
        u_ws,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    out = out_updated + out_new
    return out, state


def fused_transpose_broadcast(x: jax.Array, src_dim: int, dst_dim: int) -> jax.Array:
    """Perform 1D transpose where results are broadcasted along src_dim."""
    assert x.shape[dst_dim] == 1

    dtype = x.dtype
    mask_dtype = get_mask_dtype(dtype)
    mask_shape = list(x.shape)
    mask_size = mask_shape[src_dim]
    mask_shape[dst_dim] = mask_size
    src_mask = jax.lax.broadcasted_iota(mask_dtype, mask_shape, src_dim)
    dst_mask = jax.lax.broadcasted_iota(mask_dtype, mask_shape, dst_dim)
    mask = src_mask == dst_mask
    return jnp.where(mask, x, 0).sum(axis=src_dim, keepdims=True, dtype=dtype)


def _chunk_gates(
    gating_log: jax.Array,  # [num_chunks, chunk, aligned_num_v_heads]
    beta: jax.Array,  # [num_chunks, chunk, aligned_num_v_heads]
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-head decay cumsum, its row form and beta for stacked chunks.

    Returns [num_chunks * num_v_heads, chunk, 1] cumsum,
    [num_chunks * num_v_heads, 1, chunk] cumsum and
    [num_chunks * num_v_heads, chunk, 1] beta, chunk-major over heads.
    """
    num_chunks, chunk = gating_log.shape[0], gating_log.shape[1]

    # Compute cumulative sum of decay.
    # [num_chunks, 1, aligned_num_v_heads]
    g_cum_sum_list = [gating_log[:, :1]]
    for row in range(1, chunk):
        g_cum_sum_list.append(g_cum_sum_list[-1] + gating_log[:, row : row + 1])
    # [num_chunks, chunk, aligned_num_v_heads]
    g_cum_sum_log = jnp.concat(g_cum_sum_list, axis=1)

    if num_chunks > 1:
        # Heads sit on the (128-lane padded) last axis: take each real head's
        # lane as a column and transpose once for the row form. Pure data
        # movement, so bit-identical to the masked reduces below.
        heads = range(cfg.num_v_heads)
        g_cols, b_cols, g_rows = [], [], []
        for j in range(num_chunks):
            g2 = g_cum_sum_log[j]  # [chunk, aligned_heads]
            b2 = beta[j]
            g_t = g2.T[: cfg.num_v_heads]
            g_cols += [g2[:, h : h + 1] for h in heads]
            b_cols += [b2[:, h : h + 1] for h in heads]
            g_rows += [g_t[h : h + 1] for h in heads]
        # [num_chunks * num_v_heads, chunk, 1]
        g_cum_sum_log = jnp.stack(g_cols, axis=0)
        beta_large = jnp.stack(b_cols, axis=0)
        # [num_chunks * num_v_heads, 1, chunk]
        g_cum_sum_log_t = jnp.stack(g_rows, axis=0)
    else:
        # [num_v_heads, chunk, 1]
        g_cum_sum_log = fused_transpose_broadcast(g_cum_sum_log, src_dim=2, dst_dim=0)
        g_cum_sum_log = g_cum_sum_log[: cfg.num_v_heads]
        beta = fused_transpose_broadcast(beta, src_dim=2, dst_dim=0)
        beta_large = beta[: cfg.num_v_heads]

        # [num_v_heads, 1, chunk]
        g_cum_sum_log_t = fused_transpose_broadcast(g_cum_sum_log, src_dim=1, dst_dim=2)
    return g_cum_sum_log, g_cum_sum_log_t, beta_large


def _chunk_intra(
    q_large: jax.Array,  # [heads_kq, chunk, kq_head_dim]
    k_large: jax.Array,  # [heads_kq, chunk, kq_head_dim]
    v_large: jax.Array,  # [heads_v, chunk, v_head_dim]
    g_cum_sum_log: jax.Array,  # [heads_v, chunk, 1]
    g_cum_sum_log_t: jax.Array,  # [heads_v, 1, chunk]
    beta_large: jax.Array,  # [heads_v, chunk, 1]
    cfg: config.GDNConfig,
    tri_block_size: int | None = None,
) -> tuple[jax.Array, ...]:
    """State-independent part of a chunk; heads may stack several chunks."""

    # NOTE: Repeat along non lane/sublane dim is free.
    q_repeat = jnp.repeat(q_large, cfg.v_per_kq_head, axis=0)
    k_repeat = jnp.repeat(k_large, cfg.v_per_kq_head, axis=0)

    # [heads_v, chunk, chunk]
    g_cum_sum_diff_log = g_cum_sum_log - g_cum_sum_log_t
    gating_map = jnp.exp(g_cum_sum_diff_log)
    # [heads_v, chunk, 1]
    gating_backward = jnp.exp(-g_cum_sum_diff_log[..., -1:])
    # [heads_v, chunk, 1]
    gating_forward = jnp.exp(g_cum_sum_log)
    # [heads_v, 1, 1]
    gating_last = gating_forward[:, -1:]

    mask_dtype = get_mask_dtype(cfg.dtypes.compute)
    iota_r = jax.lax.broadcasted_iota(mask_dtype, gating_map.shape, 1)
    iota_c = jax.lax.broadcasted_iota(mask_dtype, gating_map.shape, 2)
    identity_mask = iota_r == iota_c
    strictly_lower_mask = iota_r > iota_c
    lower_mask = iota_r >= iota_c
    # [heads_v, chunk, chunk]
    gating_map_masked = jnp.where(strictly_lower_mask, gating_map, 0)

    # [heads_v, chunk, kq_head_dim]
    k_beta_repeat = k_repeat * beta_large

    # [heads_v, chunk, chunk]
    beta_k_k_t = jax.lax.dot(
        k_beta_repeat,
        k_repeat,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    ).astype(cfg.dtypes.compute)
    gating_beta_k_k_t = gating_map_masked * beta_k_k_t
    t = jnp.where(identity_mask, 1, gating_beta_k_k_t)

    # [heads_v, chunk, chunk]
    t_inv = invert_triangular_matrix(
        t, block_size=resolve_tri_block_size(cfg, tri_block_size)
    )

    # [heads_v, chunk, v_head_dim]
    v_beta_large = v_large * beta_large
    # [heads_v, chunk, kv_head_dim]
    k_beta_gating = k_beta_repeat * gating_forward
    # NOTE: If v_head_dim < mxu size, concatenating them will help increase mxu
    # utilization. Also, if v_head_dim is multiple of lane size, concat / split
    # along lane dim is free - making this optimization strictly beneficial.
    # [heads_v, chunk, v_head_dim + kq_head_dim]
    merged_v_k = jnp.concat([v_beta_large, k_beta_gating], axis=-1)
    merged_uw = jax.lax.dot(
        t_inv,
        merged_v_k,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    ).astype(cfg.dtypes.compute)

    # [heads_v, chunk, v_head_dim]
    u, w = jnp.split(merged_uw, [cfg.v_head_dim], axis=-1)

    # [heads_v, chunk, kq_head_dim]
    q_large_gating = q_repeat * gating_forward
    # [heads_v, chunk, kq_head_dim]
    k_repeat_gating = k_repeat * gating_backward

    # [heads_kq, chunk, chunk]
    out_qk = jax.lax.dot(
        q_large,
        k_large,
        dimension_numbers=(((2,), (2,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    ).astype(cfg.dtypes.compute)
    # NOTE: must perform repeat after matmul to reduce required compute.
    # [heads_v, chunk, chunk]
    out_qk = jnp.repeat(out_qk, cfg.v_per_kq_head, axis=0)
    out_qk *= gating_map
    out_qk = jnp.where(lower_mask, out_qk, 0)

    return u, w, q_large_gating, k_repeat_gating, gating_last, out_qk


def _chunk_inter(
    u: jax.Array,  # [num_v_heads, chunk, v_head_dim]
    w: jax.Array,  # [num_v_heads, chunk, kq_head_dim]
    q_large_gating: jax.Array,  # [num_v_heads, chunk, kq_head_dim]
    k_repeat_gating: jax.Array,  # [num_v_heads, chunk, kq_head_dim]
    gating_last: jax.Array,  # [num_v_heads, 1, 1]
    out_qk: jax.Array,  # [num_v_heads, chunk, chunk]
    state_prev: jax.Array,  # [num_v_heads, kq_head_dim, v_head_dim]
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """State-dependent part of one chunk."""

    # NOTE: Concatenate lhs with same rhs to leverage weight
    # stationary architecture.
    # [num_v_heads, 2 * chunk, kq_head_dim]
    merged_w_q = jnp.concat([w, q_large_gating], axis=1)
    # [num_v_heads, 2 * chunk, v_head_dim]
    merged_ws_out_updated = jax.lax.dot(
        merged_w_q,
        state_prev,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )

    # NOTE: Splitting along non sublane/lane dim is free.
    ws, out_updated = jnp.split(merged_ws_out_updated, 2, axis=1)
    ws = ws.astype(cfg.dtypes.compute)

    # [num_v_heads, chunk, v_head_dim]
    u_ws = u - ws

    # [num_v_heads, kq_head_dim, v_head_dim]
    state_new = jax.lax.dot(
        k_repeat_gating,
        u_ws,
        dimension_numbers=(((1,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )

    # [num_v_heads, kq_head_dim, v_head_dim]
    state_updated = state_prev * gating_last
    state = state_updated + state_new

    # [num_v_heads, chunk, v_head_dim]
    out_new = jax.lax.dot(
        out_qk,
        u_ws,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    out = out_updated + out_new

    return out, state


def chunked_gdn_per_seq(
    q_large: jax.Array,  # [num_kq_heads, chunk, kq_head_dim]
    k_large: jax.Array,  # [num_kq_heads, chunk, kq_head_dim]
    v_large: jax.Array,  # [num_v_heads, chunk, v_head_dim]
    gating_log: jax.Array,  # [1, chunk, aligned_num_v_heads]
    beta: jax.Array,  # [1, chunk, aligned_num_v_heads]
    state_prev: jax.Array,  # [num_v_heads, kq_head_dim, v_head_dim]
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """Perform chunked GDN over input [num_heads, chunk, head_dim]."""

    gates = _chunk_gates(gating_log, beta, cfg)
    if envs.VLLM_TPU_GDN_DIRECT_SOLVE:
        g_cum_sum_log, g_cum_sum_log_t, beta_large = gates
        beta_t = fused_transpose_broadcast(beta_large, src_dim=1, dst_dim=2)
        parts = _chunk_intra_direct(
            q_large, k_large, g_cum_sum_log, g_cum_sum_log_t, beta_t, cfg
        )
        return _chunk_inter_direct(
            q_large, k_large, v_large, beta_large, *parts, state_prev, cfg
        )
    parts = _chunk_intra(q_large, k_large, v_large, *gates, cfg)
    return _chunk_inter(*parts, state_prev, cfg)


def chunked_gdn_per_seq_pair(
    q_large: jax.Array,  # [num_kq_heads, 2 * chunk, kq_head_dim]
    k_large: jax.Array,  # [num_kq_heads, 2 * chunk, kq_head_dim]
    v_large: jax.Array,  # [num_v_heads, 2 * chunk, v_head_dim]
    gating_log: jax.Array,  # [1, 2 * chunk, aligned_num_v_heads]
    beta: jax.Array,  # [1, 2 * chunk, aligned_num_v_heads]
    state_prev: jax.Array,  # [num_v_heads, kq_head_dim, v_head_dim]
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """Chunked GDN over two consecutive chunks of one sequence.

    The state-independent work of both chunks runs once, batched over heads
    (chunk-major), then the two state updates run in order. Each chunk sees
    exactly the ops of `chunked_gdn_per_seq`. An empty second chunk (all rows
    masked) has zero inputs and unit decay, so it leaves the state unchanged.
    """
    c = cfg.sub_chunk_size
    n_v = cfg.num_v_heads

    def halves(x):
        return x[:, :c], x[:, c:]

    gates = _chunk_gates(
        jnp.concat(halves(gating_log), axis=0),
        jnp.concat(halves(beta), axis=0),
        cfg,
    )
    parts = _chunk_intra(
        jnp.concat(halves(q_large), axis=0),
        jnp.concat(halves(k_large), axis=0),
        jnp.concat(halves(v_large), axis=0),
        *gates,
        cfg,
    )
    out0, state0 = _chunk_inter(*(x[:n_v] for x in parts), state_prev, cfg)
    out1, state1 = _chunk_inter(*(x[n_v:] for x in parts), state0, cfg)
    return jnp.concat([out0, out1], axis=1), state1


def _chunked_gdn_per_seq_vhead_tiled(
    q_seq: jax.Array,
    k_seq: jax.Array,
    v_seq: jax.Array,
    gating_log_seq: jax.Array,
    beta_seq: jax.Array,
    state_seq: jax.Array,
    cfg: config.GDNConfig,
    vhead_tile: int,
) -> tuple[jax.Array, jax.Array]:
    """Run chunked GDN for one sequence in slices of ``vhead_tile`` value heads."""
    n_v = cfg.num_v_heads
    v_per_kq = cfg.v_per_kq_head
    tri_block = resolve_tri_block_size(cfg)

    if cfg.chunk_pair:
        c = cfg.sub_chunk_size
        g_log_chunks = jnp.concat([gating_log_seq[:, :c], gating_log_seq[:, c:]], axis=0)
        beta_chunks = jnp.concat([beta_seq[:, :c], beta_seq[:, c:]], axis=0)
        g_cum, g_cum_t, beta_large = _chunk_gates(g_log_chunks, beta_chunks, cfg)
    else:
        g_cum, g_cum_t, beta_large = _chunk_gates(gating_log_seq, beta_seq, cfg)

    out_tiles = []
    state_tiles = []
    for h0 in range(0, n_v, vhead_tile):
        h1 = min(n_v, h0 + vhead_tile)
        tile_nv = h1 - h0
        if h0 % v_per_kq == 0 and tile_nv % v_per_kq == 0:
            q_tile = q_seq[h0 // v_per_kq : h1 // v_per_kq]
            k_tile = k_seq[h0 // v_per_kq : h1 // v_per_kq]
            sub_kq = tile_nv // v_per_kq
        else:
            kq_ids = [h // v_per_kq for h in range(h0, h1)]
            q_tile = jnp.stack([q_seq[kq] for kq in kq_ids], axis=0)
            k_tile = jnp.stack([k_seq[kq] for kq in kq_ids], axis=0)
            sub_kq = tile_nv
        v_tile = v_seq[h0:h1]
        state_tile = state_seq[h0:h1]
        sub_cfg = dataclasses.replace(cfg, num_kq_heads=sub_kq, num_v_heads=tile_nv)

        if cfg.chunk_pair:
            c = cfg.sub_chunk_size
            g_c = jnp.concat([g_cum[h0:h1], g_cum[n_v + h0 : n_v + h1]], axis=0)
            g_ct = jnp.concat([g_cum_t[h0:h1], g_cum_t[n_v + h0 : n_v + h1]], axis=0)
            b_c = jnp.concat([beta_large[h0:h1], beta_large[n_v + h0 : n_v + h1]], axis=0)
            q_c = jnp.concat([q_tile[:, :c], q_tile[:, c:]], axis=0)
            k_c = jnp.concat([k_tile[:, :c], k_tile[:, c:]], axis=0)
            v_c = jnp.concat([v_tile[:, :c], v_tile[:, c:]], axis=0)
            parts = _chunk_intra(
                q_c, k_c, v_c, g_c, g_ct, b_c, sub_cfg, tri_block_size=tri_block
            )
            out0, st0 = _chunk_inter(*(x[:tile_nv] for x in parts), state_tile, sub_cfg)
            out1, st1 = _chunk_inter(*(x[tile_nv:] for x in parts), st0, sub_cfg)
            out_tile = jnp.concat([out0, out1], axis=1)
            state_out = st1
        else:
            g_c = g_cum[h0:h1]
            g_ct = g_cum_t[h0:h1]
            b_c = beta_large[h0:h1]
            if envs.VLLM_TPU_GDN_DIRECT_SOLVE:
                beta_t = fused_transpose_broadcast(b_c, src_dim=1, dst_dim=2)
                parts = _chunk_intra_direct(
                    q_tile, k_tile, g_c, g_ct, beta_t, sub_cfg
                )
                out_tile, state_out = _chunk_inter_direct(
                    q_tile,
                    k_tile,
                    v_tile,
                    b_c,
                    *parts,
                    state_tile,
                    sub_cfg,
                    tri_block_size=tri_block,
                )
            else:
                parts = _chunk_intra(
                    q_tile,
                    k_tile,
                    v_tile,
                    g_c,
                    g_ct,
                    b_c,
                    sub_cfg,
                    tri_block_size=tri_block,
                )
                out_tile, state_out = _chunk_inter(*parts, state_tile, sub_cfg)
        out_tiles.append(out_tile)
        state_tiles.append(state_out)
    return jnp.concat(out_tiles, axis=0), jnp.concat(state_tiles, axis=0)


def chunked_gdn(
    real_sizes: jax.Array,
    q_large: jax.Array,
    k_large: jax.Array,
    v_large: jax.Array,
    b_large: jax.Array,
    a_large: jax.Array,
    state_prev: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """Perform chunked GDN over input [seq, num_heads, chunk, head_dim].

    The returned state is [seq, 1, num_v_heads, kq_head_dim, v_head_dim]: the
    chunked path only produces the final state, so it is never taken when
    more than one checkpoint per sequence is required.
    """

    assert not cfg.use_recurrent

    mask_dtype = get_mask_dtype(cfg.dtypes.compute)
    iota = jax.lax.broadcasted_iota(
        mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1), 2
    )
    mask = iota < real_sizes.reshape(-1, 1, 1, 1).astype(mask_dtype)

    # [seqs, num_kq_heads, chunk, kq_head_dim]
    q_large = jnp.where(mask, q_large.astype(cfg.dtypes.compute), 0)
    k_large = jnp.where(mask, k_large.astype(cfg.dtypes.compute), 0)
    # [seqs, num_v_heads, chunk, v_head_dim]
    v_large = jnp.where(mask, v_large.astype(cfg.dtypes.compute), 0)

    b_large = b_large.astype(cfg.dtypes.compute)
    a_large = a_large.astype(cfg.dtypes.compute)

    a_log = a_log.reshape(1, 1, 1, -1).astype(cfg.dtypes.compute)
    dt_bias = dt_bias.reshape(1, 1, 1, -1).astype(cfg.dtypes.compute)

    # NOTE: Any element-wise computations should occur before repeat.
    q_large = l2_norm(q_large)
    q_scale = cfg.kq_head_dim**-0.5
    q_large *= q_scale
    k_large = l2_norm(k_large)

    # [seqs, 1, chunk, num_v_heads]
    beta = jax.nn.sigmoid(b_large)
    gating_log = -jnp.exp(a_log) * jax.nn.softplus(a_large + dt_bias)

    beta = jnp.where(mask, beta, 0)
    # NOTE: Masked gating_log will evaluate to jnp.exp(0)=1. gating (decay) must
    # be masked to 1 since it signifies that strength of state from previous row
    # will be 1 (i.e., no decay) if current row is invalid.
    gating_log = jnp.where(mask, gating_log, 0)

    vhead_tile = int(envs.VLLM_TPU_GDN_PREFILL_VHEAD_TILE)
    use_vhead_tile = 0 < vhead_tile < cfg.num_v_heads
    out_list = []
    state_list = []
    for idx in range(cfg.seq_tile_size):
        if use_vhead_tile:
            out, state = _chunked_gdn_per_seq_vhead_tiled(
                q_large[idx],
                k_large[idx],
                v_large[idx],
                gating_log[idx],
                beta[idx],
                state_prev[idx],
                cfg,
                vhead_tile,
            )
        else:
            per_seq_fn = chunked_gdn_per_seq_pair if cfg.chunk_pair else chunked_gdn_per_seq
            out, state = per_seq_fn(
                q_large[idx],
                k_large[idx],
                v_large[idx],
                gating_log[idx],
                beta[idx],
                state_prev[idx],
                cfg,
            )
        out_list.append(out.swapaxes(0, 1))
        state_list.append(state)
    out = jnp.stack(out_list, axis=0)
    # Single checkpoint per sequence, laid out like the recurrent path.
    state = jnp.stack(state_list, axis=0)[:, jnp.newaxis]
    return out, state


def recurrent_gdn_per_seq(
    q_compact: jax.Array,  # [num_kq_heads, chunk, 1, kq_head_dim]
    k_compact: jax.Array,  # [num_kq_heads, chunk, 1, kq_head_dim]
    k_compact_t: jax.Array,  # [num_kq_heads, chunk, kq_head_dim, 1]
    v_compact: jax.Array,  # [num_v_heads, chunk, 1, v_head_dim]
    gating_log: jax.Array,  # [num_v_heads, chunk, 1, 1]
    beta: jax.Array,  # [num_v_heads, chunk, 1, 1]
    state: jax.Array,  # [num_v_heads, kq_head_dim, v_head_dim]
    cfgs: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """Perform recurrent GDN over input [num_heads, chunk, 1, head_dim].

    The returned state stacks the post-token state of the last
    `cfgs.window_size` window positions ([window_size, num_v_heads,
    kq_head_dim, v_head_dim]); with `window_size == 1` that is just the final
    state.
    """

    out_list = []
    state_list = []
    for c_idx in range(cfgs.chunk_size):
        # [num_v_heads, 1, kq_head_dim]
        q_curr = q_compact[:, c_idx]
        q_curr = jnp.repeat(q_curr, cfgs.v_per_kq_head, axis=0)
        k_curr = k_compact[:, c_idx]
        k_curr = jnp.repeat(k_curr, cfgs.v_per_kq_head, axis=0)

        # [num_v_heads, 1, v_head_dim]
        v_curr = v_compact[:, c_idx]

        # [num_v_heads, kq_head_dim, 1]
        k_curr_t = k_compact_t[:, c_idx]
        k_curr_t = jnp.repeat(k_curr_t, cfgs.v_per_kq_head, axis=0)

        # [num_v_heads, 1, 1]
        beta_curr = beta[:, c_idx]
        gating_curr = gating_log[:, c_idx]

        # [num_v_heads, kq_head_dim, v_head_dim]
        state_updated = state * gating_curr

        # [num_v_heads, 1, v_head_dim]
        v_updated = jax.lax.dot(
            k_curr,
            state_updated,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        ).astype(cfgs.dtypes.compute)

        # [num_v_heads, 1, v_head_dim]
        v_diff = v_curr - v_updated
        v_new = beta_curr * v_diff

        # [num_v_heads, kq_head_dim, v_head_dim]
        # NOTE: Multiplication with k_curr_t needs to be deferred as much as
        # possible as it expands the dimension size by kq_head_dim.
        state_new = k_curr_t * v_new
        # [num_v_heads, kq_head_dim, v_head_dim]
        state = state_updated + state_new

        # [num_v_heads, 1, v_head_dim]
        out = jax.lax.dot(
            q_curr,
            state,
            dimension_numbers=(((2,), (1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        ).astype(cfgs.dtypes.compute)

        out_list.append(out[:, 0, :])
        # NOTE: Rows past real_sizes are masked out by the caller, so the state
        # stops changing there and trailing checkpoints simply repeat the state
        # of the last real token. Checkpoints of the positions dropped here are
        # dead code the compiler eliminates.
        if c_idx >= cfgs.chunk_size - cfgs.window_size:
            state_list.append(state)

    return jnp.stack(out_list, axis=0), jnp.stack(state_list, axis=0)


def recurrent_gdn(
    real_sizes: jax.Array,
    q_compact: jax.Array,
    k_compact: jax.Array,
    v_compact: jax.Array,
    b_compact: jax.Array,
    a_compact: jax.Array,
    state_prev: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """Perform recurrent GDN over input [seq, num_heads, chunk, 1, head_dim].

    The returned state has one checkpoint per window position: [seq,
    window_size, num_v_heads, kq_head_dim, v_head_dim]. Positions >=
    real_sizes repeat the last valid state; they are never written back to
    HBM.
    """

    mask_dtype = get_mask_dtype(cfg.dtypes.compute)
    iota = jax.lax.broadcasted_iota(
        mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
    )
    mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)

    if envs.VLLM_TPU_GDN_RECURRENT_BATCH_DOT:
        a_log_b = a_log.reshape(1, 1, 1, -1).astype(cfg.dtypes.compute)
        dt_bias_b = dt_bias.reshape(1, 1, 1, -1).astype(cfg.dtypes.compute)
        q_scale = cfg.kq_head_dim**-0.5
        out_list = []
        state_list = []
        state = state_prev
        b_size, n_v_heads = cfg.seq_tile_size, cfg.num_v_heads
        for c_idx in range(cfg.chunk_size):
            mask_c = mask[:, :, c_idx]
            q_c = jnp.where(mask_c, q_compact[:, :, c_idx].astype(cfg.dtypes.compute), 0)
            k_c = jnp.where(mask_c, k_compact[:, :, c_idx].astype(cfg.dtypes.compute), 0)
            v_curr = jnp.where(
                mask_c, v_compact[:, :, c_idx].astype(cfg.dtypes.compute), 0
            )
            q_c = l2_norm(q_c) * q_scale
            k_c = l2_norm(k_c)

            b_c = b_compact[:, :, c_idx].astype(cfg.dtypes.compute)
            a_c = a_compact[:, :, c_idx].astype(cfg.dtypes.compute)
            beta_c = jnp.where(mask_c, jax.nn.sigmoid(b_c), 0)
            gating_c = jnp.where(
                mask_c, -jnp.exp(a_log_b) * jax.nn.softplus(a_c + dt_bias_b), 0
            )
            gating_c = jnp.exp(gating_c)

            beta_curr = fused_transpose_broadcast(beta_c, src_dim=3, dst_dim=1)[
                :, :n_v_heads
            ]
            gating_curr = fused_transpose_broadcast(gating_c, src_dim=3, dst_dim=1)[
                :, :n_v_heads
            ]

            state_updated = state * gating_curr
            kq_merged = jnp.repeat(
                jnp.concat([k_c, q_c], axis=2), cfg.v_per_kq_head, axis=1
            )
            kq_proj = jax.lax.dot_general(
                kq_merged.reshape(-1, 2, cfg.kq_head_dim),
                state_updated.reshape(-1, cfg.kq_head_dim, cfg.v_head_dim),
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            ).astype(cfg.dtypes.compute).reshape(b_size, n_v_heads, 2, cfg.v_head_dim)
            v_updated = kq_proj[:, :, :1, :]
            out_decayed = kq_proj[:, :, 1:, :]

            v_new = beta_curr * (v_curr - v_updated)
            qk_dot = jnp.repeat(
                jnp.sum(
                    q_c.astype(jnp.float32) * k_c.astype(jnp.float32),
                    axis=-1,
                    keepdims=True,
                ),
                cfg.v_per_kq_head,
                axis=1,
            )
            out_c = (out_decayed + qk_dot * v_new).astype(cfg.dtypes.compute)

            k_curr_t = jnp.repeat(
                fused_transpose_broadcast(k_c, src_dim=3, dst_dim=2),
                cfg.v_per_kq_head,
                axis=1,
            )
            state = state_updated + k_curr_t * v_new

            out_list.append(out_c[:, :, 0, :])
            if c_idx >= cfg.chunk_size - cfg.window_size:
                state_list.append(state)

        return jnp.stack(out_list, axis=1), jnp.stack(state_list, axis=1)

    # [seqs, num_kq_heads, chunk, 1, kq_head_dim]
    q_compact = jnp.where(mask, q_compact.astype(cfg.dtypes.compute), 0)
    k_compact = jnp.where(mask, k_compact.astype(cfg.dtypes.compute), 0)
    # [seqs, num_v_heads, chunk, 1, v_head_dim]
    v_compact = jnp.where(mask, v_compact.astype(cfg.dtypes.compute), 0)

    b_compact = b_compact.astype(cfg.dtypes.compute)
    a_compact = a_compact.astype(cfg.dtypes.compute)

    a_log = a_log.reshape(1, 1, 1, 1, -1).astype(cfg.dtypes.compute)
    dt_bias = dt_bias.reshape(1, 1, 1, 1, -1).astype(cfg.dtypes.compute)

    # [seqs, num_kq_heads, chunk, 1, kq_head_dim]
    q_compact = l2_norm(q_compact)
    q_scale = cfg.kq_head_dim**-0.5
    q_compact *= q_scale
    k_compact = l2_norm(k_compact)
    k_compact_t = fused_transpose_broadcast(k_compact, src_dim=4, dst_dim=3)

    beta = jax.nn.sigmoid(b_compact)
    gating_log = -jnp.exp(a_log) * jax.nn.softplus(a_compact + dt_bias)

    beta = jnp.where(mask, beta, 0)
    # NOTE: Masked gating_log will evaluate to jnp.exp(0)=1. gating (decay) must
    # be masked to 1 since it signifies that strength of state from previous row
    # will be 1 (i.e., no decay) if current row is invalid.
    gating_log = jnp.where(mask, gating_log, 0)
    gating_log = jnp.exp(gating_log)

    beta = fused_transpose_broadcast(beta, src_dim=4, dst_dim=1)
    beta = beta[:, : cfg.num_v_heads]
    gating_log = fused_transpose_broadcast(gating_log, src_dim=4, dst_dim=1)
    gating_log = gating_log[:, : cfg.num_v_heads]

    out_list = []
    new_state_list = []

    for idx in range(cfg.seq_tile_size):
        out, state = recurrent_gdn_per_seq(
            q_compact[idx],
            k_compact[idx],
            k_compact_t[idx],
            v_compact[idx],
            gating_log[idx],
            beta[idx],
            state_prev[idx],
            cfg,
        )
        out_list.append(out)
        new_state_list.append(state)

    out = jnp.stack(out_list, axis=0)
    new_recurrent_state = jnp.stack(new_state_list, axis=0)

    return out, new_recurrent_state
