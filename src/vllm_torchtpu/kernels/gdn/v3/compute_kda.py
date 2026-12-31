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
"""Compute kernels for KDA (Kimi Delta Attention) linear attention.

The KDA counterpart of `compute_gdn`, sharing its tiling, state layout and
helpers. The one structural difference is the gate: KDA's is per-channel,
so decay is rank-3 over (row, col, channel) rather than a per-head scalar,
which is what drives the split intra-chunk solve in
`chunked_kda_per_seq`.
"""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.gdn.v3 import compute_gdn, config


def _l2_norm_f32(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    """L2-normalize along the last dim, accumulating in float32.

    Deliberately not `compute_gdn.l2_norm`, which accumulates in the input
    dtype. KDA runs q/k through the per-channel gate, so a bf16 sum of
    squares here loses enough precision to show up against the fp64
    goldens.
    """
    x_f32 = x.astype(jnp.float32)
    inv_norm = jax.lax.rsqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_norm).astype(x.dtype)


def activate_beta(b: jax.Array, cfg: config.GDNConfig) -> jax.Array:
    """Delta-rule step size: `beta_scale * sigmoid(b)`, in [0, beta_scale)."""
    beta = jax.nn.sigmoid(b.astype(jnp.float32))
    if cfg.beta_scale != 1.0:
        beta = beta * cfg.beta_scale
    return beta


def activate_gate(
    a: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Array:
    """Turn the raw gate `a` into a per-channel log-decay.

    `a_log` and `dt_bias` arrive already reshaped to broadcast against `a`;
    the two callers work in different ranks, so they do that themselves.

    Both forms return values <= 0, which is what the chunked solve relies on
    (see `chunked_kda_per_seq`): the cumulative gate must be monotonically
    decreasing so every causal exponent `g_r - g_t` is non-positive.
    """
    a_f32 = a.astype(jnp.float32)
    if cfg.gate_lower_bound is None:
        # Unbounded: the decay can reach 0, i.e. a channel forgets entirely.
        return -jnp.exp(a_log) * jax.nn.softplus(a_f32 + dt_bias)
    # Bounded: the log-decay is floored at `gate_lower_bound`, so the
    # per-token decay never drops below exp(gate_lower_bound).
    return cfg.gate_lower_bound * jax.nn.sigmoid(jnp.exp(a_log) * (a_f32 + dt_bias))


# exp overflows float32 at ~88.7. The causal entries of a factored diagonal
# block multiply factors of opposite exponent, but the masked upper triangle
# multiplies two up-to-this-large ones, so twice this stays finite too.
_MAX_DIAG_EXPONENT = 40.0


def _factored_diagonal(cfg: config.GDNConfig, block_size: int) -> bool:
    """Whether the diagonal sub-blocks can take the factored GEMM.

    Factored through the sub-block's middle row, a diagonal block's factors
    carry exponents up to |gate_lower_bound| * ceil(block_size / 2): 40 at
    -5.0 and block_size 16. An unbounded gate (Kimi-Linear) has no such bound
    and keeps the exact pairwise differences.
    """
    if cfg.gate_lower_bound is None:
        return False
    return -cfg.gate_lower_bound * ((block_size + 1) // 2) <= _MAX_DIAG_EXPONENT


def _chunk_cumsum(x: jax.Array) -> jax.Array:
    """Inclusive cumsum of x [H, C, K] along C.

    A log-step scan inside each 8-row sublane tile, whose rolls stay within
    one vreg, then each tile adds the running total of the tile before it.
    A chunk that is not whole tiles takes the serial add (tiles of one row).
    """
    n, c, k = x.shape
    tile = 8 if c % 8 == 0 else 1
    tiles = x.reshape(n * c // tile, tile, k)
    row = jax.lax.broadcasted_iota(jnp.int32, tiles.shape, 1)
    shift = 1
    while shift < tile:
        rolled = pltpu.roll(tiles, shift, 1)
        tiles = tiles + jnp.where(row >= shift, rolled, 0.0)
        shift *= 2
    tiles = tiles.reshape(n, c // tile, tile, k)
    out = [tiles[:, 0]]
    for t in range(1, c // tile):
        out.append(tiles[:, t] + out[-1][:, tile - 1 : tile])
    return jnp.concat(out, axis=1)


def _forward_substitute(L: jax.Array, rhs: jax.Array) -> jax.Array:
    """Solve (I + StrictTril(L)) x = rhs for L [H, B, B], rhs [H, B, C].

    Row by row with the heads on sublanes: x[i] = rhs[i] - sum_{j<i} L[i, j]
    x[j], where each L[:, i, j] is one lane broadcast shared by all heads.
    Only the strict lower triangle of L is read.
    """
    L_by_pair = jnp.transpose(L, (1, 2, 0))  # [i, j, H]
    rhs_by_row = jnp.swapaxes(rhs, 0, 1)  # [B, H, C]
    rows = []
    for i in range(rhs.shape[1]):
        x_i = rhs_by_row[i]
        for j in range(i):
            x_i = x_i - L_by_pair[i, j][:, None] * rows[j]
        rows.append(x_i)
    return jnp.swapaxes(jnp.stack(rows), 0, 1)


def chunked_kda_per_seq(
    q_large: jax.Array,  # (num_kq_heads, chunk, kq_head_dim)
    k_large: jax.Array,  # (num_kq_heads, chunk, kq_head_dim)
    v_large: jax.Array,  # (num_v_heads, chunk, v_head_dim)
    gating_log: jax.Array,  # KDA specific: (num_v_heads, chunk, kq_head_dim)
    beta: jax.Array,  # (1, chunk, num_v_heads)
    state_prev: jax.Array,  # (num_v_heads, kq_head_dim, v_head_dim), or
    # (num_v_heads, v_head_dim, kq_head_dim) with cfg.transposed_state
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    block_size = min(cfg.triangular_block_size, cfg.chunk_size)
    assert cfg.chunk_size % block_size == 0, (
        f"chunk_size ({cfg.chunk_size}) must be divisible by "
        f"triangular block_size ({block_size})"
    )
    q = jnp.repeat(q_large, cfg.v_per_kq_head, axis=0)
    k = jnp.repeat(k_large, cfg.v_per_kq_head, axis=0)

    beta = compute_gdn.fused_transpose_broadcast(beta, src_dim=2, dst_dim=0)
    beta = beta[: cfg.num_v_heads]

    g_cumsum = _chunk_cumsum(gating_log)

    # The chunk is partitioned into sub-blocks of `block_size`. For each row
    # sub-block r_b we compute the attention scores (Aqk) and Householder
    # transition blocks (L) against every column block, then immediately use
    # L[r_b, :r_b] to forward-substitute that row strip of T_inv.
    #
    # Diagonal and off-diagonal blocks take different paths.
    #
    # The quantity wanted is, for every causal pair (r, t),
    #   Aqk[h, r, t] = sum_k q[h, r, k] * k[h, t, k]
    #                        * exp(g_cumsum[h, r, k] - g_cumsum[h, t, k])
    # KDA's gate is per-channel, so that decay is rank-3 over (r, t, k) and
    # the sum over k cannot be folded into a plain matmul. Factoring it
    # through a per-sub-block anchor restores the matmul:
    #   exp(g_r - g_ref) * exp(g_ref - g_t)
    # but those two factors are a tiny*huge pair. Their product is
    # exp(g_r - g_t) <= 1 while individually they can each saturate float32's
    # exp range.
    #
    # Off-diagonal (c_b < r_b), g_ref separates the rows from the columns:
    # g_cumsum[t] >= g_ref for every column and g_r <= g_ref for every row, so
    # both exponents are provably <= 0, neither can overflow, and underflow to
    # 0 is the right answer -- a fully decayed contribution. That block is the
    # factored GEMM on the MXU.
    #
    # On the diagonal the rows and columns are the same tokens, so g_ref
    # cannot sit between them and one factor has to carry a positive exponent.
    # Kimi-Linear's gate is unbounded and reaches -1736 for a *single* token,
    # so one factor goes to 0 and the other to inf: 0 * inf = NaN. On real
    # layer-0 weights that was 26 of 32 heads NaN, reaching the sampler as
    # non-finite logits. Those blocks take exact pairwise differences
    # g_r - g_t on the VPU, which stays <= 0 for causal pairs because
    # g_cumsum is monotonically decreasing.
    #
    # Hence the precondition `activate_gate` upholds and `fused_conv1d_gdn`
    # validates: the activated gate is <= 0, i.e. `gate_lower_bound` is
    # negative when given.
    #
    # A bounded gate lets the diagonal take the factored GEMM too (see
    # `_factored_diagonal`), which replaces the rank-4 [H, BC, BC, K] VPU
    # contraction and the pairwise decays of the forward substitution.
    num_blocks = cfg.chunk_size // block_size
    factored_diag = _factored_diagonal(cfg, block_size)

    identity_chunk = jnp.eye(cfg.chunk_size, dtype=jnp.float32)
    causal_mask_block = (
        jnp.arange(block_size)[:, None] >= jnp.arange(block_size)[None, :]
    )

    aqk_row_strips = []
    t_inv_row_strips = []

    for r_b in range(num_blocks):
        r_start, r_end = r_b * block_size, (r_b + 1) * block_size

        q_row = q[:, r_start:r_end]
        k_row = k[:, r_start:r_end]
        beta_row = beta[:, r_start:r_end]
        g_row = g_cumsum[:, r_start:r_end]
        # Off-diagonal anchor: row 0 of the current sub-block.
        g_ref = g_row[:, :1, :]

        aqk_col_blocks = []

        if r_b > 0:
            # Off-diagonal: every column block before r_b at once, factored
            # through g_ref, GEMM on the MXU. [H, 2*BC, K] @ [H, r_start, K]^T
            # -> [H, 2*BC, r_start], giving both Aqk[r_b, :r_b] and
            # L[r_b, :r_b] in one instruction.
            up = jnp.exp(g_row - g_ref)
            qk_scaled_merged = jnp.concat([q_row * up, (k_row * beta_row) * up], axis=1)
            k_past_scaled = k[:, :r_start] * jnp.exp(g_ref - g_cumsum[:, :r_start])
            gemm_out = jax.lax.dot(
                qk_scaled_merged,
                k_past_scaled,
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            b_aqk, L_past = jnp.split(gemm_out, 2, axis=1)
            aqk_col_blocks.append(b_aqk)

        for c_b in range(r_b, num_blocks):
            c_start, c_end = c_b * block_size, (c_b + 1) * block_size
            k_col = k[:, c_start:c_end]
            g_col = g_cumsum[:, c_start:c_end]

            if c_b == r_b and factored_diag:
                # Diagonal, bounded gate: factored through the sub-block's
                # middle row (exponents bounded by `_factored_diagonal`), at
                # full f32 precision as the exact VPU path it replaces.
                g_mid = g_row[:, block_size // 2 : block_size // 2 + 1, :]
                up = jnp.exp(g_row - g_mid)
                qk_scaled_merged = jnp.concat(
                    [q_row * up, (k_row * beta_row) * up], axis=1
                )
                gemm_out = jax.lax.dot(
                    qk_scaled_merged,
                    k_row * jnp.exp(g_mid - g_row),
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    precision=jax.lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                )
                b_aqk, diag_L = jnp.split(gemm_out, 2, axis=1)
                b_aqk = jnp.where(causal_mask_block[None, :, :], b_aqk, 0.0)
                aqk_col_blocks.append(b_aqk)

            elif c_b == r_b:
                # Diagonal: exact pairwise differences on the VPU. [H, BC,
                # BC, K].
                delta_g = g_row[:, :, None, :] - g_col[:, None, :, :]
                decay_diag = jnp.exp(jnp.minimum(delta_g, 0.0))
                k_col_decayed = k_col[:, None, :, :] * decay_diag

                # Exact channel contraction: sum_k (q[r] * k[c] * decay).
                b_aqk = jnp.sum(q_row[:, :, None, :] * k_col_decayed, axis=-1)
                b_aqk = jnp.where(causal_mask_block[None, :, :], b_aqk, 0.0)
                aqk_col_blocks.append(b_aqk)

            else:
                b_zero = jnp.zeros(
                    (cfg.num_v_heads, block_size, block_size), dtype=jnp.float32
                )
                aqk_col_blocks.append(b_zero)

        # concat into: [H, BC, chunk_size]
        aqk_row_strips.append(jnp.concat(aqk_col_blocks, axis=2))

        # Solve T_inv for the Current Row Sub-Block r_b
        # target to invert: (I + StrictTril(L)) @ T_inv = I
        # for row block r_b:
        #   T_inv[r_b, :] = (I[r_b, :] - L[r_b, :r_b] @ T_inv[:r_b, :])
        target_rhs = jnp.broadcast_to(
            identity_chunk[None, r_start:r_end, :],
            (cfg.num_v_heads, block_size, cfg.chunk_size),
        )

        if r_b > 0:
            # Subtract the already-solved rows: L_past @ T_inv_past.
            T_inv_past = jnp.concat(
                t_inv_row_strips, axis=1
            )  # [H, r_start, chunk_size]
            prev_contribution = jax.lax.dot(
                L_past,
                T_inv_past,
                dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            target_rhs = target_rhs - prev_contribution

        if factored_diag:
            t_inv_row_strips.append(_forward_substitute(diag_L, target_rhs))
            continue

        # Unbounded gate: row-by-row forward substitution, building each L
        # row from pairwise channel decays against the preceding tokens.
        x_local_rows = [target_rhs[:, 0, :]]
        for i in range(1, block_size):
            delta_g_i = g_row[:, i : i + 1, :] - g_row[:, :i, :]
            k_decayed_prev = k_row[:, :i, :] * jnp.exp(jnp.minimum(delta_g_i, 0.0))

            # Transition row: beta[i] * k[i] @ (k[:i] * decay)^T
            L_row_i = jnp.sum(
                (k_row[:, i : i + 1, :] * beta_row[:, i : i + 1, :]) * k_decayed_prev,
                axis=-1,
            )  # [H, i]

            # x[i] = rhs[i] - sum_{j < i} (L[i, j] * x[j])
            solved_so_far = jnp.stack(x_local_rows, axis=1)  # [H, i, chunk_size]
            x_local_rows.append(
                target_rhs[:, i, :]
                - jnp.sum(L_row_i[..., None] * solved_so_far, axis=1)
            )

        t_inv_row_strips.append(jnp.stack(x_local_rows, axis=1))

    Aqk = jnp.concat(aqk_row_strips, axis=1)  # [H, chunk_size, chunk_size]
    T_inv = jnp.concat(t_inv_row_strips, axis=1)  # [H, chunk_size, chunk_size]

    v_beta = v_large * beta
    k_beta_gating = (k * beta) * jnp.exp(g_cumsum)

    merged_v_k = jnp.concat([v_beta, k_beta_gating], axis=-1)
    merged_uw = jax.lax.dot(
        T_inv,
        merged_v_k,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )

    u, w = jnp.split(merged_uw, [cfg.v_head_dim], axis=-1)

    q_gated = q * jnp.exp(g_cumsum)
    wq = jnp.concat([w, q_gated], axis=1)
    # A transposed state is [n_v, d_v, d_k] (see `recurrent_kda_decode`).
    transposed = cfg.transposed_state
    ws_and_out = jax.lax.dot_general(
        wq,
        state_prev,
        (((2,), (2 if transposed else 1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    ws, out_updated = jnp.split(ws_and_out, 2, axis=1)

    u_ws = u - ws

    g_last = g_cumsum[:, -1:, :]
    k_gating_last = k * jnp.exp(g_last - g_cumsum)
    new_factors = (u_ws, k_gating_last) if transposed else (k_gating_last, u_ws)
    state_new = jax.lax.dot_general(
        *new_factors,
        (((1,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    decay_last = jnp.exp(g_last if transposed else g_last.swapaxes(1, 2))
    state = state_prev * decay_last + state_new

    out_new = jax.lax.dot(
        Aqk,
        u_ws,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    out = (out_updated + out_new).astype(cfg.dtypes.compute)

    return out, state


def chunked_kda(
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
    mask_dtype = compute_gdn.get_mask_dtype(cfg.dtypes.compute)
    iota = jax.lax.broadcasted_iota(
        mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1), 2
    )
    mask = iota < real_sizes.reshape(-1, 1, 1, 1).astype(mask_dtype)

    # (seqs, num_kq_heads, chunk, kq_head_dim)
    q_large = jnp.where(mask, q_large.astype(jnp.float32), 0.0)
    k_large = jnp.where(mask, k_large.astype(jnp.float32), 0.0)
    # (seqs, num_v_heads, chunk, v_head_dim)
    v_large = jnp.where(mask, v_large.astype(jnp.float32), 0.0)

    q_large = _l2_norm_f32(q_large)
    q_scale = cfg.kq_head_dim**-0.5
    q_large *= q_scale
    k_large = _l2_norm_f32(k_large)

    # (seqs, 1, chunk, num_v_heads)
    beta = activate_beta(b_large, cfg)
    beta = jnp.where(mask, beta, 0.0)

    a_log_kda = a_log.reshape(1, -1, 1, 1).astype(jnp.float32)
    dt_bias_kda = dt_bias.reshape(1, cfg.num_v_heads, 1, cfg.kq_head_dim).astype(
        jnp.float32
    )
    gating_log = activate_gate(a_large, a_log_kda, dt_bias_kda, cfg)
    gating_log = jnp.where(mask, gating_log, 0)

    # The tile's solves run back to back, each resuming from the state the
    # one before it left. Rows past real_sizes are masked above, so a solve
    # holding none leaves the state as it was.
    solve = cfg.kda_solve_chunk_size
    solve_cfg = dataclasses.replace(cfg, tile_size=solve, solve_chunk_size=None)
    out_list = []
    state_list = []
    for idx in range(cfg.seq_tile_size):
        state = state_prev[idx]
        outs = []
        for start in range(0, cfg.chunk_size, solve):
            rows = slice(start, start + solve)
            out, state = chunked_kda_per_seq(
                q_large[idx][:, rows],
                k_large[idx][:, rows],
                v_large[idx][:, rows],
                gating_log[idx][:, rows],
                beta[idx][:, rows],
                state,
                solve_cfg,
            )
            outs.append(out)
        out_list.append(jnp.concat(outs, axis=1).swapaxes(0, 1))
        state_list.append(state)
    out = jnp.stack(out_list, axis=0)
    # Chunked KDA is only selected for a one-checkpoint window; speculative
    # verify uses the recurrent scan below.
    state = jnp.stack(state_list, axis=0)[:, jnp.newaxis]
    return out, state


def _recurrent_inputs(
    real_sizes: jax.Array,
    q_compact: jax.Array,
    k_compact: jax.Array,
    v_compact: jax.Array,
    b_compact: jax.Array,
    a_compact: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Masked, normalized q/k/v, beta [seq, n_v, chunk, 1, 1] and decay.

    The decay is exp(gate), [seq, n_v, chunk, kq_head_dim]. Rows past
    `real_sizes` get zero q/k/v/beta and a unit decay, so they leave the
    state untouched.
    """
    mask_dtype = compute_gdn.get_mask_dtype(cfg.dtypes.compute)
    iota = jax.lax.broadcasted_iota(
        mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
    )
    mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)

    q = jnp.where(mask, q_compact.astype(cfg.dtypes.compute), 0.0)
    k = jnp.where(mask, k_compact.astype(cfg.dtypes.compute), 0.0)
    v = jnp.where(mask, v_compact.astype(cfg.dtypes.compute), 0.0)

    q = _l2_norm_f32(q) * (cfg.kq_head_dim**-0.5)
    k = _l2_norm_f32(k)

    # Delta rule step-size beta in [0, beta_scale]
    beta = activate_beta(b_compact, cfg)
    beta = jnp.where(mask, beta, 0.0)
    beta = compute_gdn.fused_transpose_broadcast(beta, src_dim=4, dst_dim=1)
    beta = beta[:, : cfg.num_v_heads]

    a_log_kda = a_log.reshape(1, cfg.num_v_heads, 1, 1, 1).astype(jnp.float32)
    dt_bias_kda = dt_bias.reshape(1, cfg.num_v_heads, 1, 1, cfg.kq_head_dim).astype(
        jnp.float32
    )
    gating_log = activate_gate(a_compact, a_log_kda, dt_bias_kda, cfg)
    gating_log = jnp.where(mask, gating_log, 0.0)
    gating_decay = jnp.exp(gating_log)[:, :, :, 0, :]
    return q, k, v, beta, gating_decay


def recurrent_kda(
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
    """Run the token recurrence and retain one state per verify position.

    BATCHED speculative decode sets ``chunk_size == window_size`` so every
    post-token state is retained. The ordinary decode case is the degenerate
    one-token window. Invalid ragged tail rows have q/k/v/beta zeroed and a
    unit decay, therefore their output is zero and their state is unchanged;
    memory_ref only writes checkpoints belonging to real rows.
    """
    q, k, v, beta, gating_decay = _recurrent_inputs(
        real_sizes,
        q_compact,
        k_compact,
        v_compact,
        b_compact,
        a_compact,
        a_log,
        dt_bias,
        cfg,
    )

    # Flatten `(seq_tile_size, num_v_heads)` into one leading batch axis for
    # rank-3 `[B * n_v, 2, d_k] x [B * n_v, d_k, d_v]` `jax.lax.dot_general`
    # with `dimension_numbers=(((2,), (1,)), ((0,), (0,)))`, fusing
    # `[k_heads, q_heads]` along the length-2 axis. A transposed state is
    # [d_v, d_k] (see `recurrent_kda_decode`) and contracts its axis 2.
    transposed = cfg.transposed_state
    out_list = []
    state_list = []
    state = state_prev
    for c_idx in range(cfg.chunk_size):
        q_c = q[:, :, c_idx]
        k_c = k[:, :, c_idx]
        v_heads = v[:, :, c_idx]
        beta_heads = beta[:, :, c_idx]
        if transposed:
            decay = gating_decay[:, :, c_idx, None, :]
        else:
            decay = gating_decay[:, :, c_idx, :, None]

        # 1. State decay update
        state_updated = state * decay

        # 2. Fused [k, q] projection against state
        # Repeat Q and K for GQA. K3 currently has one V head per QK head,
        # but keeping this here preserves the generic KDA ABI.
        b_size, n_v_heads = cfg.seq_tile_size, cfg.num_v_heads
        kq_merged = jnp.repeat(
            jnp.concat([k_c, q_c], axis=2), cfg.v_per_kq_head, axis=1
        )
        kq_merged_flat = kq_merged.reshape(-1, 2, cfg.kq_head_dim)
        state_updated_flat = state_updated.reshape(-1, *state_updated.shape[-2:])
        kq_proj_flat = jax.lax.dot_general(
            kq_merged_flat,
            state_updated_flat,
            dimension_numbers=(((2,), (2 if transposed else 1,)), ((0,), (0,))),
            preferred_element_type=jnp.float32,
        ).astype(cfg.dtypes.compute)
        kq_proj = kq_proj_flat.reshape(b_size, n_v_heads, 2, cfg.v_head_dim)
        v_updated = kq_proj[:, :, :1, :]
        out_decayed = kq_proj[:, :, 1:, :]

        # 3. Output difference and rank-1 correction (fp32 inner-product reduction)
        v_new = beta_heads * (v_heads - v_updated)
        qk_dot = jnp.repeat(
            jnp.sum(
                q_c.astype(jnp.float32) * k_c.astype(jnp.float32),
                axis=-1,
                keepdims=True,
            ),
            cfg.v_per_kq_head,
            axis=1,
        )
        out = (out_decayed + qk_dot * v_new).astype(cfg.dtypes.compute)

        # 4. State rank-1 update
        if transposed:
            v_new_t = compute_gdn.fused_transpose_broadcast(v_new, src_dim=3, dst_dim=2)
            state = state_updated + v_new_t * jnp.repeat(k_c, cfg.v_per_kq_head, axis=1)
        else:
            k_heads_t = jnp.repeat(
                compute_gdn.fused_transpose_broadcast(k_c, src_dim=3, dst_dim=2),
                cfg.v_per_kq_head,
                axis=1,
            )
            state = state_updated + k_heads_t * v_new

        out_list.append(out[:, :, 0, :])
        # Rows past real_sizes are masked out above, so the state stops
        # changing there and trailing checkpoints repeat the state of the last
        # real token. Checkpoints of the positions dropped here are dead code
        # that the compiler eliminates.
        if c_idx >= cfg.chunk_size - cfg.window_size:
            state_list.append(state)

    return jnp.stack(out_list, axis=1), jnp.stack(state_list, axis=1)


def recurrent_kda_decode(
    real_sizes: jax.Array,  # [seq]
    q_compact: jax.Array,  # [seq, num_kq_heads, 1, 1, kq_head_dim]
    k_compact: jax.Array,  # [seq, num_kq_heads, 1, 1, kq_head_dim]
    v_compact: jax.Array,  # [seq, num_v_heads, 1, 1, v_head_dim]
    b_compact: jax.Array,  # [seq, 1, 1, 1, aligned_num_v_heads]
    a_compact: jax.Array,  # [seq, num_v_heads, 1, 1, kq_head_dim]
    load_state: Callable[[int, int], jax.Array],
    store_state: Callable[[int, int, jax.Array], None],
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.GDNConfig,
) -> jax.Array:
    """`recurrent_kda` for one token per sequence, one (seq, v head) state at a time.

    A tile's states do not fit in vregs, so `recurrent_kda` round-trips each
    whole-tile intermediate through VMEM. Here each [kq_head_dim, v_head_dim]
    state is loaded with `load_state(seq, head)`, updated with the same ops in
    the same order, and stored with `store_state(seq, head, state)`.

    With `cfg.transposed_state` the states are [v_head_dim, kq_head_dim]:
    the decay and the key are then rows (sublane broadcasts) and only the
    delta-rule correction needs a column, where the stored layout needs two
    (the decay and the key) of the lane-crossing work that bounds this loop.

    Returns the output, [seq, 1, num_v_heads, v_head_dim].
    """
    assert cfg.chunk_size == 1 and cfg.window_size == 1
    q, k, v, beta, gating_decay = _recurrent_inputs(
        real_sizes,
        q_compact,
        k_compact,
        v_compact,
        b_compact,
        a_compact,
        a_log,
        dt_bias,
        cfg,
    )

    q_c = q[:, :, 0]  # [seq, n_kq, 1, d_k]
    k_c = k[:, :, 0]
    v_heads = v[:, :, 0]  # [seq, n_v, 1, d_v]
    beta_heads = beta[:, :, 0]  # [seq, n_v, 1, 1]
    qk_dot = jnp.sum(
        q_c.astype(jnp.float32) * k_c.astype(jnp.float32), axis=-1, keepdims=True
    )  # [seq, n_kq, 1, 1]
    transposed = cfg.transposed_state
    if transposed:
        decay = gating_decay[:, :, 0, None, :]  # [seq, n_v, 1, d_k]
    else:
        decay = gating_decay[:, :, 0, :, None]  # [seq, n_v, d_k, 1]
        k_t = compute_gdn.fused_transpose_broadcast(k_c, src_dim=3, dst_dim=2)
    # The contracted state axis: d_k is the rows, or the lanes when transposed.
    state_dims = (((1,), (1 if transposed else 0,)), ((), ()))

    outs = []
    for seq in range(cfg.seq_tile_size):
        heads = []
        for h in range(cfg.num_v_heads):
            g = h // cfg.v_per_kq_head
            state = load_state(seq, h) * decay[seq, h]
            kq = jnp.concat([k_c[seq, g], q_c[seq, g]], axis=0)  # [2, d_k]
            kq_proj = jax.lax.dot_general(
                kq,
                state,
                dimension_numbers=state_dims,
                preferred_element_type=jnp.float32,
            ).astype(cfg.dtypes.compute)
            v_new = beta_heads[seq, h] * (v_heads[seq, h] - kq_proj[:1])
            heads.append(
                (kq_proj[1:] + qk_dot[seq, g] * v_new).astype(cfg.dtypes.compute)
            )
            if transposed:
                v_new_t = compute_gdn.fused_transpose_broadcast(
                    v_new, src_dim=1, dst_dim=0
                )  # [d_v, 1]
                store_state(seq, h, state + v_new_t * k_c[seq, g])
            else:
                store_state(seq, h, state + k_t[seq, g] * v_new)
        outs.append(jnp.concat(heads, axis=0))  # [n_v, d_v]
    return jnp.stack(outs, axis=0)[:, None]
