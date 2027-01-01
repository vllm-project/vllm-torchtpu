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
`_intra_chunk`.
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
    (see `_intra_chunk`): the cumulative gate must be monotonically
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


def _unit_lower_inverses(ls: list[jax.Array]) -> jax.Array:
    """(I + StrictTril(L))^-1 of each L [H, B, B] in ls, as [H, B, len(ls) * B].

    The blocks sit side by side on the lanes and the heads on the sublanes,
    so each row of the forward substitution serves every block of every
    head. Only the strict lower triangle of each L is read.
    """
    heads, block, _ = ls[0].shape
    # Mosaic lowers the lane gather below only with whole 8-row head groups.
    pad = -heads % 8
    packed = jnp.pad(jnp.concat(ls, axis=2), ((0, pad), (0, 0), (0, 0)))
    by_row = jnp.swapaxes(packed, 0, 1)  # [B, H, len(ls) * B]
    lane = jax.lax.broadcasted_iota(jnp.int32, by_row.shape[1:], 1)
    col = lane % block
    rows = []
    for i in range(block):
        x_i = (col == i).astype(jnp.float32)
        for j in range(i):
            # L[h, i, j] of lane's block, broadcast over that block's lanes.
            coef = jnp.take_along_axis(by_row[i], lane - col + j, axis=-1)
            x_i = x_i - coef * rows[j]
        rows.append(x_i)
    return jnp.swapaxes(jnp.stack(rows), 0, 1)[:heads]


def _batched_matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    return jax.lax.dot_general(
        a, b, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
    )


def _factored_scores(
    q: jax.Array,  # [H, C, K]
    k: jax.Array,  # [H, C, K]
    beta: jax.Array,  # [H, C, 1]
    g_cumsum: jax.Array,  # [H, C, K]
    block_size: int,
) -> tuple[jax.Array, list[jax.Array], jax.Array]:
    """Aqk, L's diagonal blocks and L's strictly block-lower part, all as GEMMs.

    Needs a gate bounded as `_factored_diagonal` checks. Returns Aqk [H, C, C]
    (causal), the diagonal blocks [H, B, B] each, and [H, C, C].
    """
    n_v, chunk, _ = q.shape
    num_blocks = chunk // block_size
    causal_mask_block = (
        jnp.arange(block_size)[:, None] >= jnp.arange(block_size)[None, :]
    )

    # Diagonal blocks, factored through each sub-block's middle row, at full
    # f32 precision as the exact VPU path they replace.
    aqk_diag, l_diag = [], []
    for r_b in range(num_blocks):
        rows = slice(r_b * block_size, (r_b + 1) * block_size)
        g_row = g_cumsum[:, rows]
        g_mid = g_row[:, block_size // 2 : block_size // 2 + 1, :]
        up = jnp.exp(g_row - g_mid)
        b_aqk, b_l = jnp.split(
            jax.lax.dot(
                jnp.concat(
                    [q[:, rows] * up, (k[:, rows] * beta[:, rows]) * up], axis=1
                ),
                k[:, rows] * jnp.exp(g_mid - g_row),
                dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            ),
            2,
            axis=1,
        )
        aqk_diag.append(jnp.where(causal_mask_block[None], b_aqk, 0.0))
        l_diag.append(b_l)

    # Off-diagonal blocks: each row sub-block against all the columns before
    # it in one GEMM, factored through the sub-block's first row.
    aqk_strips, l_strips = [], []
    for r_b in range(num_blocks):
        r_start, r_end = r_b * block_size, (r_b + 1) * block_size
        aqk_blocks, l_blocks = [], []
        if r_b > 0:
            g_row = g_cumsum[:, r_start:r_end]
            g_ref = g_row[:, :1, :]
            up = jnp.exp(g_row - g_ref)
            k_row = k[:, r_start:r_end] * beta[:, r_start:r_end]
            b_aqk, b_l = jnp.split(
                jax.lax.dot(
                    jnp.concat([q[:, r_start:r_end] * up, k_row * up], axis=1),
                    k[:, :r_start] * jnp.exp(g_ref - g_cumsum[:, :r_start]),
                    dimension_numbers=(((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                ),
                2,
                axis=1,
            )
            aqk_blocks.append(b_aqk)
            l_blocks.append(b_l)
        aqk_blocks.append(aqk_diag[r_b])
        if r_end < chunk:
            aqk_blocks.append(jnp.zeros((n_v, block_size, chunk - r_end), jnp.float32))
        l_blocks.append(jnp.zeros((n_v, block_size, chunk - r_start), jnp.float32))
        aqk_strips.append(jnp.concat(aqk_blocks, axis=2))
        l_strips.append(jnp.concat(l_blocks, axis=2))
    return jnp.concat(aqk_strips, axis=1), l_diag, jnp.concat(l_strips, axis=1)


def _factored_wy(
    l_diag: list[jax.Array],  # [H, B, B] each
    l_off: jax.Array,  # [H, C, C], strictly block lower
    rhs: jax.Array,  # [H, C, N]
) -> jax.Array:
    """(I + StrictTril(L))^-1 @ rhs, from the parts `_factored_scores` returns.

    With D the inverses of the diagonal blocks (exact, `_unit_lower_inverses`)
    and M = D @ l_off, (I + L)^-1 = (I + M)^-1 D. M is strictly block lower,
    so M^n = 0 for n blocks and (I + M)^-1 = (I - M)(I + M^2)(I + M^4)...
    up to the first power of two >= n: log2(n) dependent MXU rounds instead
    of one forward substitution per block.
    """
    num_blocks = len(l_diag)
    block_size = l_diag[0].shape[1]
    inverses = _unit_lower_inverses(l_diag)  # [H, B, C]
    lane = jax.lax.broadcasted_iota(jnp.int32, inverses.shape, 2)
    d_inv = jnp.concat(
        [
            jnp.where(lane // block_size == r_b, inverses, 0.0)
            for r_b in range(num_blocks)
        ],
        axis=1,
    )
    if num_blocks == 1:
        return _batched_matmul(d_inv, rhs)
    # This issue order (M, D @ rhs, then M's powers) schedules ~5% fewer
    # bundles than computing every power first.
    powers = [_batched_matmul(d_inv, l_off)]  # M, M^2, M^4, ...
    x = _batched_matmul(d_inv, rhs)
    while 2 ** len(powers) < num_blocks:
        powers.append(_batched_matmul(powers[-1], powers[-1]))
    x = x - _batched_matmul(powers[0], x)
    for m_power in powers[1:]:
        x = x + _batched_matmul(m_power, x)
    return x


def _triangular_block_size(cfg: config.GDNConfig) -> int:
    block_size = min(cfg.triangular_block_size, cfg.chunk_size)
    assert cfg.chunk_size % block_size == 0, (
        f"chunk_size ({cfg.chunk_size}) must be divisible by "
        f"triangular block_size ({block_size})"
    )
    return block_size


def _solve_operands(
    q_large: jax.Array,  # (num_kq_heads, chunk, kq_head_dim)
    k_large: jax.Array,  # (num_kq_heads, chunk, kq_head_dim)
    gating_log: jax.Array,  # (num_v_heads, chunk, kq_head_dim)
    beta: jax.Array,  # (1, chunk, num_v_heads)
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """q and k per value head, beta [n_v, chunk, 1] and the gate's cumsum."""
    _triangular_block_size(cfg)  # Reject a bad chunk before any kernel op.
    q = jnp.repeat(q_large, cfg.v_per_kq_head, axis=0)
    k = jnp.repeat(k_large, cfg.v_per_kq_head, axis=0)
    beta = compute_gdn.fused_transpose_broadcast(beta, src_dim=2, dst_dim=0)
    return q, k, beta[: cfg.num_v_heads], _chunk_cumsum(gating_log)


def _intra_chunk(
    q: jax.Array,  # [H, C, K]
    k: jax.Array,  # [H, C, K]
    beta: jax.Array,  # [H, C, 1]
    g_cumsum: jax.Array,  # [H, C, K]
    cfg: config.GDNConfig,
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """The state-independent part of a solve.

    Returns `wy(rhs) -> (Aqk, (I + L)^-1 @ rhs)`.
    """
    block_size = _triangular_block_size(cfg)

    # The chunk is partitioned into sub-blocks of `block_size`. For each row
    # sub-block r_b we compute the attention scores (Aqk) and Householder
    # transition blocks (L) against every column block.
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
    # `_factored_diagonal` and `_factored_wy`), which replaces the rank-4
    # [H, BC, BC, K] VPU contraction and the pairwise decays of the forward
    # substitution.
    if _factored_diagonal(cfg, block_size):
        aqk, l_diag, l_off = _factored_scores(q, k, beta, g_cumsum, block_size)
        return lambda rhs: (aqk, _factored_wy(l_diag, l_off, rhs))
    aqk, t_inv = _unbounded_intra_chunk(q, k, beta, g_cumsum, cfg, block_size)
    return lambda rhs: (aqk, _batched_matmul(t_inv, rhs))


def _chunk_output_and_state(
    wy: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    q: jax.Array,
    k: jax.Array,
    v_large: jax.Array,
    beta: jax.Array,
    g_cumsum: jax.Array,
    state_prev: jax.Array,
    cfg: config.GDNConfig,
) -> tuple[jax.Array, jax.Array]:
    """A solve's output and the state after it, from its `_intra_chunk`."""
    v_beta = v_large * beta
    k_beta_gating = (k * beta) * jnp.exp(g_cumsum)
    Aqk, merged_uw = wy(jnp.concat([v_beta, k_beta_gating], axis=-1))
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

    out_new = _batched_matmul(Aqk, u_ws)
    out = (out_updated + out_new).astype(cfg.dtypes.compute)

    return out, state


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
    """One solve on its own; `chunked_kda` runs a tile's solves together."""
    q, k, beta, g_cumsum = _solve_operands(q_large, k_large, gating_log, beta, cfg)
    wy = _intra_chunk(q, k, beta, g_cumsum, cfg)
    return _chunk_output_and_state(wy, q, k, v_large, beta, g_cumsum, state_prev, cfg)


def _unbounded_intra_chunk(
    q: jax.Array,  # [H, C, K]
    k: jax.Array,  # [H, C, K]
    beta: jax.Array,  # [H, C, 1]
    g_cumsum: jax.Array,  # [H, C, K]
    cfg: config.GDNConfig,
    block_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Aqk and T_inv = (I + L)^-1 for an unbounded gate (Kimi-Linear).

    The diagonal blocks take exact pairwise gate differences on the VPU (see
    `_intra_chunk`); each row sub-block of T_inv is forward-substituted
    right after the blocks before it.
    """
    num_blocks = cfg.chunk_size // block_size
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

        aqk_col_blocks = []

        if r_b > 0:
            # Off-diagonal: every column block before r_b at once, factored
            # through row 0 of the sub-block, GEMM on the MXU.
            # [H, 2*BC, K] @ [H, r_start, K]^T -> [H, 2*BC, r_start], giving
            # both Aqk[r_b, :r_b] and L[r_b, :r_b] in one instruction.
            g_ref = g_row[:, :1, :]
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

        # Diagonal: exact pairwise differences on the VPU. [H, BC, BC, K].
        delta_g = g_row[:, :, None, :] - g_row[:, None, :, :]
        decay_diag = jnp.exp(jnp.minimum(delta_g, 0.0))
        k_col_decayed = k_row[:, None, :, :] * decay_diag

        # Exact channel contraction: sum_k (q[r] * k[c] * decay).
        b_aqk = jnp.sum(q_row[:, :, None, :] * k_col_decayed, axis=-1)
        b_aqk = jnp.where(causal_mask_block[None, :, :], b_aqk, 0.0)
        aqk_col_blocks.append(b_aqk)

        for _ in range(r_b + 1, num_blocks):
            aqk_col_blocks.append(
                jnp.zeros((cfg.num_v_heads, block_size, block_size), dtype=jnp.float32)
            )

        # concat into: [H, BC, chunk_size]
        aqk_row_strips.append(jnp.concat(aqk_col_blocks, axis=2))

        # Solve T_inv for the current row sub-block r_b:
        #   T_inv[r_b, :] = (I[r_b, :] - L[r_b, :r_b] @ T_inv[:r_b, :])
        target_rhs = jnp.broadcast_to(
            identity_chunk[None, r_start:r_end, :],
            (cfg.num_v_heads, block_size, cfg.chunk_size),
        )

        if r_b > 0:
            T_inv_past = jnp.concat(t_inv_row_strips, axis=1)
            target_rhs = target_rhs - _batched_matmul(L_past, T_inv_past)

        # Row-by-row forward substitution, building each L row from pairwise
        # channel decays against the preceding tokens.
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
    return Aqk, T_inv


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
        # Every solve's state-independent part first, then the state chain:
        # the later solves' intra-chunk work fills the units while the earlier
        # ones wait on MXU rounds.
        solves = []
        for start in range(0, cfg.chunk_size, solve):
            rows = slice(start, start + solve)
            operands = _solve_operands(
                q_large[idx][:, rows],
                k_large[idx][:, rows],
                gating_log[idx][:, rows],
                beta[idx][:, rows],
                solve_cfg,
            )
            solves.append((rows, operands, _intra_chunk(*operands, solve_cfg)))
        outs = []
        for rows, (q, k, b, g_cumsum), wy in solves:
            out, state = _chunk_output_and_state(
                wy, q, k, v_large[idx][:, rows], b, g_cumsum, state, solve_cfg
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
