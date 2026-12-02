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
"""FlashNucleus: lane-parallel certified sampling monoid and exact fallback.

Replaces full-vocab TP all-gather and multi-pass threshold search with a
single-pass associative monoid accumulated independently across TPU's 128
native vector lanes (``j % 128 == lane``):

    M_c = (m_c, l_c, (v_c^1, id_c^1), ..., (v_c^{K_lane}, id_c^{K_lane}),
           r_rem_c, [g_c, gid_c, gz_c])

Exact Certification Theorem:
    Let ``theta_cert = max_{shard s, lane c} r_rem^{(s)}[c]`` (tightened with
    ``v_{K_send}`` when trimming per-shard candidates before TP all-gather).
    Every vocabulary token ``j`` with scaled logit ``z_j > theta_cert`` is
    provably in ``C_> = {(v, id) : v > theta_cert}``, with no excluded token
    able to tie any element of ``C_>``. Using the exact global online-softmax
    normalizer ``(m*, l*)``:
      - Greedy (``T <= eps``): always exact via ``(m*, lowest-ID argmax)``.
      - Pure temperature (``top_k`` disabled, ``top_p >= 1``): always exact via
        counter-based Threefry-2x32-20 online Gumbel-max.
      - Top-k (``1 <= top_k < V``): exact (including ties at the k-th value)
        whenever ``|C_>| >= top_k``.
      - Top-p (``top_p < 1``): exact (including ties at the p-cutoff) whenever
        all valid tokens lie in ``C_>`` or
        ``sum_{c in C_>} exp(v_c - m*) / l* >= top_p + margin``.
    Uncertified rows execute an exact on-device micro-batched ``lax.scan`` +
    ``lax.cond`` fallback (<= 8 rows/chunk; the certified path skips the
    fallback) for both ``TP=1`` and ``TP>1``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.typing import DTypeLike

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

LOG2E = 1.4426950408889634
NEG_INF = -1e30
INT32_MAX = int(jnp.iinfo(jnp.int32).max)
LANE_WIDTH = 128
SUBLANE_WIDTH = 8
# 4 candidates per 128-lane bucket (512 local candidates/shard) reduces lane
# collisions on frequency-ordered SentencePiece vocabularies where common tokens
# cluster into early IDs on shard 0.
DEFAULT_K_LANE = 4
CERT_PROB_MARGIN = 1e-5
SAMPLING_EPS = 1e-5
_TF_ROTS = (13, 15, 26, 6, 17, 29, 16, 24)
_TF_KS_PARITY = 0x1BD11BDA
_TF_DEFAULT_ROUNDS = 20

ShardMonoid = tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]


def _rotl32(x: jax.Array, r: int) -> jax.Array:
    return (x << jnp.uint32(r)) | (x >> jnp.uint32(32 - r))


def _threefry2x32_uniform(
    key0: jax.Array,
    key1: jax.Array,
    c0: jax.Array,
    c1: jax.Array,
    rounds: int = _TF_DEFAULT_ROUNDS,
) -> jax.Array:
    """Stateless counter-based Threefry-2x32-20 uniform in ``[1e-7, 1 - 1e-7]``."""
    k0 = key0.astype(jnp.uint32)
    k1 = key1.astype(jnp.uint32)
    ks = (k0, k1, k0 ^ k1 ^ jnp.uint32(_TF_KS_PARITY))
    x0 = c0.astype(jnp.uint32) + k0
    x1 = c1.astype(jnp.uint32) + k1
    for r in range(rounds):
        x0 = x0 + x1
        x1 = _rotl32(x1, _TF_ROTS[r & 7]) ^ x0
        if (r & 3) == 3:
            inj = (r + 1) >> 2
            x0 = x0 + ks[inj % 3]
            x1 = x1 + ks[(inj + 1) % 3] + jnp.uint32(inj)
    u_bits = (x0 >> jnp.uint32(9)) | jnp.uint32(0x3F800000)
    u = lax.bitcast_convert_type(u_bits, jnp.float32) - jnp.float32(1.0)
    return jnp.clip(u, jnp.float32(1e-7), jnp.float32(1.0 - 1e-7))


def _gumbel_from_uniform(u: jax.Array) -> jax.Array:
    u_safe = jnp.clip(u, jnp.float32(1e-7), jnp.float32(1.0 - 1e-7))
    return -jnp.log(-jnp.log(u_safe))


def _resolve_logit_dtype(
    x_dtype: DTypeLike, weight_dtype: DTypeLike, keep_fp32_logits: bool
) -> DTypeLike:
    return jnp.float32 if keep_fp32_logits else jnp.result_type(x_dtype, weight_dtype)


def _dot_lm_head(
    x: jax.Array,
    weight: jax.Array,
    dot_dims: lax.DotDimensionNumbers,
) -> jax.Array:
    """Computes ``x @ weight`` in fp32 without truncating fp32 operands."""
    if x.dtype == jnp.float32 or weight.dtype == jnp.float32:
        # Use Precision.HIGHEST when either operand is float32 so TPU MXU does
        # not truncate float32 mantissas to bf16. Mosaic requires matching
        # float32 operand dtypes under Precision.HIGHEST.
        return lax.dot_general(
            x.astype(jnp.float32),
            weight.astype(jnp.float32),
            dot_dims,
            precision=lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
    return lax.dot_general(
        x,
        weight,
        dot_dims,
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )


def _round_through_dtype(
    z: jax.Array, out_dtype: DTypeLike, *, enforce_xla_round: bool
) -> jax.Array:
    """Rounds ``z`` through ``out_dtype`` without XLA folding the round-trip."""
    rounded = z.astype(out_dtype)
    if enforce_xla_round:
        rounded = lax.optimization_barrier(rounded)
    return rounded.astype(jnp.float32)


def _apply_logit_postprocess(
    z: jax.Array,
    *,
    out_dtype: DTypeLike,
    scale: float,
    soft_cap: float | None,
    enforce_xla_round: bool = True,
) -> jax.Array:
    """Applies ``soft_cap`` then ``scale`` in fp32, rounding through ``out_dtype``."""
    keep_fp32 = jnp.dtype(out_dtype) == jnp.float32
    z_out = (
        z.astype(jnp.float32)
        if keep_fp32
        else _round_through_dtype(z, out_dtype, enforce_xla_round=enforce_xla_round)
    )
    if soft_cap is not None:
        z_out = jnp.float32(soft_cap) * jnp.tanh(z_out * jnp.float32(1.0 / soft_cap))
        if not keep_fp32:
            z_out = _round_through_dtype(
                z_out, out_dtype, enforce_xla_round=enforce_xla_round
            )
    if scale != 1.0:
        z_out = z_out * jnp.float32(scale)
        if not keep_fp32:
            z_out = _round_through_dtype(
                z_out, out_dtype, enforce_xla_round=enforce_xla_round
            )
    return z_out


def flash_nucleus_shard_xla(
    logits: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    k_lane: int = DEFAULT_K_LANE,
    with_gumbel: bool = False,
    seed0: jax.Array | None = None,
    seed1: jax.Array | None = None,
) -> ShardMonoid:
    """Pure-JAX lane-parallel certified monoid over pre-projected shard logits."""
    assert k_lane >= 1, f"k_lane must be >= 1, got {k_lane}"
    batch_size, shard_vocab = logits.shape
    vstart = vocab_start.astype(jnp.int32).reshape(())
    valid_v = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    cols = jnp.arange(shard_vocab, dtype=jnp.int32)[None, :]
    is_valid = cols < valid_v
    z = logits.astype(jnp.float32) * inv_temp[:, None]
    z = jnp.where(is_valid, z, jnp.float32(NEG_INF))

    m_s = jnp.max(z, axis=-1)
    l_s = jnp.sum(
        jnp.where(is_valid, jnp.exp2((z - m_s[:, None]) * LOG2E), jnp.float32(0.0)),
        axis=-1,
    )
    has_valid = jnp.any(is_valid, axis=-1)
    gid_s = jnp.where(
        has_valid,
        jnp.argmax(z, axis=-1).astype(jnp.int32) + vstart,
        jnp.int32(INT32_MAX),
    )

    tail = shard_vocab % LANE_WIDTH
    z_pad = (
        jnp.pad(
            z, ((0, 0), (0, LANE_WIDTH - tail)), constant_values=jnp.float32(NEG_INF)
        )
        if tail
        else z
    )
    n_stripes = z_pad.shape[1] // LANE_WIDTH
    z3 = z_pad.reshape(batch_size, n_stripes, LANE_WIDTH)
    lane_iota = jnp.arange(LANE_WIDTH, dtype=jnp.int32)[None, :]
    s_iota = jnp.arange(n_stripes, dtype=jnp.int32)[None, :, None]
    cur = z3
    cv_list, ci_list = [], []
    for _ in range(k_lane):
        idx = jnp.argmax(cur, axis=1).astype(jnp.int32)
        val = jnp.take_along_axis(cur, idx[:, None, :], axis=1)[:, 0, :]
        cid = jnp.where(
            val > jnp.float32(NEG_INF * 0.5),
            idx * LANE_WIDTH + lane_iota + vstart,
            jnp.int32(-1),
        )
        cv_list.append(val)
        ci_list.append(cid)
        cur = jnp.where(s_iota == idx[:, None, :], jnp.float32(NEG_INF), cur)
    th_s = jnp.max(cur, axis=(1, 2))
    cv_s = jnp.concatenate(cv_list, axis=-1)
    ci_s = jnp.concatenate(ci_list, axis=-1)

    if with_gumbel:
        assert seed0 is not None and seed1 is not None
        row_iota = jnp.arange(batch_size, dtype=jnp.uint32)[:, None]
        g_ids_i32 = cols + vstart
        u = _threefry2x32_uniform(
            seed0[:, None], seed1[:, None], g_ids_i32.astype(jnp.uint32), row_iota
        )
        noisy = jnp.where(is_valid, z + _gumbel_from_uniform(u), jnp.float32(NEG_INF))
        gv_s = jnp.max(noisy, axis=-1)
        g_local = jnp.argmax(noisy, axis=-1).astype(jnp.int32)
        gi_s = jnp.where(has_valid, g_local + vstart, jnp.int32(INT32_MAX))
        gz_s = jnp.where(
            has_valid,
            jnp.take_along_axis(z, g_local[:, None], axis=-1)[:, 0],
            jnp.float32(NEG_INF),
        )
    else:
        gv_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
        gi_s = jnp.zeros((batch_size,), dtype=jnp.int32)
        gz_s = jnp.full((batch_size,), NEG_INF, dtype=jnp.float32)
    return m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s, gz_s


def _sample_from_monoid_with_rank(
    m_star: jax.Array,
    l_star: jax.Array,
    theta_cert: jax.Array,
    greedy_id: jax.Array,
    cand_vals: jax.Array,
    cand_ids: jax.Array,
    gumbel_id: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    *,
    has_gumbel: bool = False,
    gumbel_z: jax.Array | None = None,
    total_vocab: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Samples exact tokens, cert mask, log-probs, candidate ranks, and rank_exact."""
    batch_size, k_width = cand_vals.shape
    neg_vals, s_ids = lax.sort_key_val(
        -cand_vals, cand_ids, dimension=-1, is_stable=True
    )
    s_vals = -neg_vals
    safe_l = jnp.maximum(l_star, jnp.float32(1e-30))
    valid = (s_vals > theta_cert[:, None]) & (s_ids >= 0)
    s_probs_global = jnp.where(
        valid,
        jnp.exp2((s_vals - m_star[:, None]) * LOG2E) / safe_l[:, None],
        jnp.float32(0.0),
    )
    m_cert = jnp.sum(s_probs_global, axis=-1)
    n_cert = jnp.sum(valid.astype(jnp.int32), axis=-1)

    is_greedy = temperatures <= SAMPLING_EPS
    has_topk = (
        (top_k > 0) & (top_k < total_vocab) if total_vocab is not None else top_k > 0
    )
    has_topp = top_p < 1.0
    is_pure_temp = (~is_greedy) & (~has_topk) & (~has_topp)

    # All valid tokens are in C_> when theta_cert <= NEG_INF / 2.
    # Otherwise require strict margin above top_p so top_p near 1.0 with
    # excluded tail mass routes cleanly to exact fallback.
    all_in_cand = theta_cert <= jnp.float32(NEG_INF * 0.5)
    cert_topk = has_topk & (all_in_cand | (n_cert >= top_k))
    cert_topp = (
        (~has_topk)
        & has_topp
        & (all_in_cand | (m_cert >= (top_p + jnp.float32(CERT_PROB_MARGIN))))
    )
    cert_pure = is_pure_temp & jnp.bool_(has_gumbel)
    certified = is_greedy | cert_pure | cert_topk | cert_topp

    rows = jnp.arange(batch_size)
    k_idx = jnp.clip(top_k - 1, 0, k_width - 1)
    k_cut = s_vals[rows, k_idx]
    eff_valid = jnp.where(
        certified[:, None],
        valid,
        (s_vals > jnp.float32(NEG_INF * 0.5)) & (s_ids >= 0),
    )
    keep_k = jnp.where(
        has_topk[:, None], eff_valid & (s_vals >= k_cut[:, None]), eff_valid
    )
    l_after_k = jnp.where(keep_k, s_vals, -jnp.inf)

    probs_renorm = jax.nn.softmax(l_after_k, axis=-1)
    probs_for_topp = jnp.where(
        (has_topk | ~certified)[:, None], probs_renorm, s_probs_global
    )
    cs = jnp.cumsum(probs_for_topp, axis=-1)
    ge_mask = cs >= top_p[:, None]
    any_ge = jnp.any(ge_mask, axis=-1)
    first_ge = jnp.argmax(ge_mask, axis=-1)
    p_cut = jnp.where(any_ge, probs_for_topp[rows, first_ge], jnp.float32(0.0))
    keep_p = jnp.where(
        has_topp[:, None], keep_k & (probs_for_topp >= p_cut[:, None]), keep_k
    )
    final_logits = jnp.where(keep_p, l_after_k, -jnp.inf)

    assert u_cand.shape[1] >= k_width, (
        f"u_cand width {u_cand.shape[1]} < candidate width {k_width}"
    )
    win_col = jnp.argmax(
        final_logits + _gumbel_from_uniform(u_cand[:, :k_width]), axis=-1
    )
    sampled_tok = s_ids[rows, win_col]
    sampled_z = s_vals[rows, win_col]
    if has_gumbel:
        assert gumbel_z is not None, "gumbel_z must be provided when has_gumbel=True"
        sampled_tok = jnp.where(is_pure_temp, gumbel_id, sampled_tok)
        sampled_z = jnp.where(is_pure_temp, gumbel_z, sampled_z)
    final_tok = jnp.where(is_greedy, greedy_id, sampled_tok).astype(jnp.int32)
    final_z = jnp.where(is_greedy, m_star, sampled_z)
    log_probs = final_z - m_star - jnp.log(safe_l)
    # Count all valid candidates with scaled logit >= final_z (matching vLLM's
    # inclusive 1-based selected_token_ranks); exact iff all tokens >= final_z
    # lie strictly above theta_cert (or all valid tokens are in C_>).
    fast_rank = jnp.sum(
        (valid & (s_vals >= final_z[:, None])).astype(jnp.int32), axis=-1
    )
    rank_exact = all_in_cand | (final_z > theta_cert)
    return final_tok, certified, log_probs, fast_rank, rank_exact


def flash_nucleus_sample_from_monoid(
    m_star: jax.Array,
    l_star: jax.Array,
    theta_cert: jax.Array,
    greedy_id: jax.Array,
    cand_vals: jax.Array,
    cand_ids: jax.Array,
    gumbel_id: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    *,
    has_gumbel: bool = False,
    gumbel_z: jax.Array | None = None,
    total_vocab: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Samples exact tokens, certification mask, and sampled-token log-probs."""
    tok, cert, log_probs, _, _ = _sample_from_monoid_with_rank(
        m_star,
        l_star,
        theta_cert,
        greedy_id,
        cand_vals,
        cand_ids,
        gumbel_id,
        temperatures,
        top_k,
        top_p,
        u_cand,
        has_gumbel=has_gumbel,
        gumbel_z=gumbel_z,
        total_vocab=total_vocab,
    )
    return tok, cert, log_probs


def _exact_fallback_chunk(
    x_c: jax.Array,
    weight: jax.Array,
    temps_c: jax.Array,
    topk_c: jax.Array,
    topp_c: jax.Array,
    seed0_c: jax.Array,
    seed1_c: jax.Array,
    row_ids_c: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    fast_tok_c: jax.Array,
    fast_lp_c: jax.Array,
    cert_c: jax.Array,
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool,
    scale: float,
    soft_cap: float | None,
    tp_axis_name: str | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact full-vocab 4-way bit-sliced fallback on one micro-batch chunk.

    Returns ``(tokens, log_probs, ranks)`` where ``ranks`` are inclusive
    1-based counts of valid logits ``>= z_selected``. Rows with ``cert_c=True``
    keep ``fast_tok_c`` and ``fast_lp_c`` untouched to avoid selection bias.
    """
    dims = (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    z_local = _dot_lm_head(x_c, weight, dims)
    out_dtype = _resolve_logit_dtype(x_c.dtype, weight.dtype, keep_fp32_logits)
    z_local = _apply_logit_postprocess(
        z_local, out_dtype=out_dtype, scale=scale, soft_cap=soft_cap
    )
    chunk_rows, shard_vocab = z_local.shape
    vstart = vocab_start.astype(jnp.int32).reshape(())
    valid_v = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    local_cols = jnp.arange(shard_vocab, dtype=jnp.int32)
    z_local = jnp.where(local_cols[None, :] < valid_v, z_local, -jnp.inf)
    local_ids = local_cols + vstart

    if tp_axis_name is not None:
        z = lax.all_gather(z_local, axis_name=tp_axis_name, axis=-1, tiled=True)
        v_ids = lax.all_gather(local_ids, axis_name=tp_axis_name, axis=-1, tiled=True)
    else:
        z = z_local
        v_ids = local_ids

    is_greedy = temps_c <= SAMPLING_EPS
    greedy_idx = jnp.argmax(z, axis=-1)
    greedy_tok = v_ids[greedy_idx].astype(jnp.int32)
    inv_t = jnp.where(is_greedy, jnp.float32(1.0), jnp.float32(1.0) / temps_c)
    scaled = z * inv_t[:, None]

    # Exact 16-round 4-way top-k search over monotonic int32 keys.
    valid = scaled > -jnp.inf
    valid_vocab = jnp.sum(valid[0].astype(jnp.int32))
    has_topk = (topk_c > 0) & (topk_c < valid_vocab)
    canon = jnp.where(scaled == 0.0, jnp.float32(0.0), scaled)
    bits = lax.bitcast_convert_type(canon, jnp.int32)
    keys = jnp.where(
        valid,
        jnp.bitwise_xor(bits, jnp.where(bits < 0, jnp.int32(INT32_MAX), jnp.int32(0))),
        jnp.int32(jnp.iinfo(jnp.int32).min),
    )

    def _count_quarter(q1: jax.Array, q2: jax.Array, q3: jax.Array) -> jax.Array:
        return (
            (jnp.sum((keys >= q1).astype(jnp.int32), axis=-1) >= topk_c).astype(
                jnp.int32
            )
            + (jnp.sum((keys >= q2).astype(jnp.int32), axis=-1) >= topk_c).astype(
                jnp.int32
            )
            + (jnp.sum((keys >= q3).astype(jnp.int32), axis=-1) >= topk_c).astype(
                jnp.int32
            )
        )

    j0 = _count_quarter(jnp.int32((-1) << 30), jnp.int32(0), jnp.int32(1 << 30))
    prefix_k = (j0 - jnp.int32(2)) << jnp.int32(30)

    def _k_step(r: jax.Array, pref: jax.Array) -> jax.Array:
        shift = jnp.int32(32) - jnp.int32(2) * (r + jnp.int32(1))
        j = _count_quarter(
            (pref | (jnp.int32(1) << shift))[:, None],
            (pref | (jnp.int32(2) << shift))[:, None],
            (pref | (jnp.int32(3) << shift))[:, None],
        )
        return pref | (j << shift)

    theta_k = lax.fori_loop(1, 16, _k_step, prefix_k)
    after_k = jnp.where(
        has_topk[:, None],
        jnp.where(valid & (keys >= theta_k[:, None]), scaled, -jnp.inf),
        scaled,
    )

    # Exact 15-round 4-way top-p search over float32 probabilities in [0, 1].
    probs = jax.nn.softmax(after_k, axis=-1)
    zeros = jnp.zeros_like(probs)

    def _p_step(r: jax.Array, pref: jax.Array) -> jax.Array:
        shift = jnp.int32(30) - jnp.int32(2) * (r + jnp.int32(1))
        q1 = lax.bitcast_convert_type(pref | (jnp.int32(1) << shift), jnp.float32)[
            :, None
        ]
        q2 = lax.bitcast_convert_type(pref | (jnp.int32(2) << shift), jnp.float32)[
            :, None
        ]
        q3 = lax.bitcast_convert_type(pref | (jnp.int32(3) << shift), jnp.float32)[
            :, None
        ]
        m1 = jnp.sum(jnp.where(probs >= q1, probs, zeros), axis=-1)
        m2 = jnp.sum(jnp.where(probs >= q2, probs, zeros), axis=-1)
        m3 = jnp.sum(jnp.where(probs >= q3, probs, zeros), axis=-1)
        j = (
            (m1 >= topp_c).astype(jnp.int32)
            + (m2 >= topp_c).astype(jnp.int32)
            + (m3 >= topp_c).astype(jnp.int32)
        )
        return pref | (j << shift)

    p_cut_bits = lax.fori_loop(
        0, 15, _p_step, jnp.zeros((chunk_rows,), dtype=jnp.int32)
    )
    p_cut = lax.bitcast_convert_type(p_cut_bits, jnp.float32)
    masked = jnp.where(
        (topp_c < 1.0)[:, None],
        jnp.where(probs >= p_cut[:, None], after_k, -jnp.inf),
        after_k,
    )

    u = _threefry2x32_uniform(
        seed0_c[:, None] ^ jnp.uint32(0x9E3779B9),
        seed1_c[:, None],
        v_ids[None, :].astype(jnp.uint32),
        row_ids_c[:, None].astype(jnp.uint32),
    )
    sampled_idx = jnp.argmax(masked + _gumbel_from_uniform(u), axis=-1)
    sampled = v_ids[sampled_idx].astype(jnp.int32)
    win_idx = jnp.where(is_greedy, greedy_idx, sampled_idx)
    fb_tok = jnp.where(is_greedy, greedy_tok, sampled)
    m_c = jnp.max(scaled, axis=-1)
    l_c = jnp.sum(
        jnp.where(valid, jnp.exp(scaled - m_c[:, None]), jnp.float32(0.0)),
        axis=-1,
    )
    z_win = scaled[jnp.arange(chunk_rows), win_idx]
    fb_lp = z_win - m_c - jnp.log(jnp.maximum(l_c, jnp.float32(1e-30)))
    # Keep already-certified fast_tok / fast_lp untouched (e.g. pure-temp tail
    # draws that only entered fallback for exact rank) to avoid selection bias.
    tok = jnp.where(cert_c, fast_tok_c, fb_tok)
    log_prob = jnp.where(cert_c, fast_lp_c, fb_lp)
    z_of_fast = jnp.max(
        jnp.where(valid & (v_ids[None, :] == fast_tok_c[:, None]), scaled, -jnp.inf),
        axis=-1,
    )
    z_rank_ref = jnp.where(cert_c, z_of_fast, z_win)
    rank = jnp.sum((valid & (scaled >= z_rank_ref[:, None])).astype(jnp.int32), axis=-1)
    return tok, log_prob, rank


def _exact_microbatched_fallback(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    fast_tok: jax.Array,
    fast_log_prob: jax.Array,
    fast_rank: jax.Array,
    cert: jax.Array,
    skip_fallback: jax.Array,
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool,
    scale: float,
    soft_cap: float | None,
    tp_axis_name: str | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Micro-batched selective exact fallback (``<= 8`` rows per chunk).

    Caps static fallback HBM scratch to ``[8, V]`` (~8 MiB at V=262K) and skips
    all certified 8-row chunks via ``lax.cond``.
    """
    batch_size, hidden_size = x.shape
    m_fb = min(batch_size, SUBLANE_WIDTH)
    b_fb = ((batch_size + m_fb - 1) // m_fb) * m_fb
    pad = b_fb - batch_size
    row_ids = jnp.arange(b_fb, dtype=jnp.int32)

    if pad > 0:
        x_p = jnp.pad(x, ((0, pad), (0, 0)))
        t_p = jnp.pad(temperatures, ((0, pad),), constant_values=0.0)
        k_p = jnp.pad(top_k, ((0, pad),), constant_values=0)
        p_p = jnp.pad(top_p, ((0, pad),), constant_values=1.0)
        s0_p = jnp.pad(seed0, ((0, pad),), constant_values=0)
        s1_p = jnp.pad(seed1, ((0, pad),), constant_values=0)
        ft_p = jnp.pad(fast_tok, ((0, pad),), constant_values=0)
        flp_p = jnp.pad(fast_log_prob, ((0, pad),), constant_values=0.0)
        fr_p = jnp.pad(fast_rank, ((0, pad),), constant_values=1)
        c_p = jnp.pad(cert, ((0, pad),), constant_values=True)
        sk_p = jnp.pad(skip_fallback, ((0, pad),), constant_values=True)
    else:
        x_p, t_p, k_p, p_p = x, temperatures, top_k, top_p
        s0_p, s1_p = seed0, seed1
        ft_p, flp_p, fr_p = fast_tok, fast_log_prob, fast_rank
        c_p, sk_p = cert, skip_fallback

    n_chunks = b_fb // m_fb
    xs = (
        x_p.reshape(n_chunks, m_fb, hidden_size),
        t_p.reshape(n_chunks, m_fb),
        k_p.reshape(n_chunks, m_fb),
        p_p.reshape(n_chunks, m_fb),
        s0_p.reshape(n_chunks, m_fb),
        s1_p.reshape(n_chunks, m_fb),
        row_ids.reshape(n_chunks, m_fb),
        ft_p.reshape(n_chunks, m_fb),
        flp_p.reshape(n_chunks, m_fb),
        fr_p.reshape(n_chunks, m_fb),
        c_p.reshape(n_chunks, m_fb),
        sk_p.reshape(n_chunks, m_fb),
    )

    def _scan_body(_carry, chunk):
        x_c, t_c, k_c, p_c, s0_c, s1_c, rid_c, ft_c, flp_c, fr_c, c_c, sk_c = chunk

        def _run_fb(_):
            fb_tok, fb_lp, fb_rank = _exact_fallback_chunk(
                x_c,
                weight,
                t_c,
                k_c,
                p_c,
                s0_c,
                s1_c,
                rid_c,
                vocab_start,
                num_padding,
                ft_c,
                flp_c,
                c_c,
                weight_transposed=weight_transposed,
                keep_fp32_logits=keep_fp32_logits,
                scale=scale,
                soft_cap=soft_cap,
                tp_axis_name=tp_axis_name,
            )
            return fb_tok, fb_lp, jnp.where(sk_c, fr_c, fb_rank)

        tok_c, lp_c, rk_c = lax.cond(
            jnp.all(sk_c),
            lambda _: (ft_c, flp_c, fr_c),
            _run_fb,
            None,
        )
        return None, (tok_c, lp_c, rk_c)

    _, (out_tok, out_lp, out_rk) = lax.scan(_scan_body, None, xs)
    return (
        out_tok.reshape(b_fb)[:batch_size],
        out_lp.reshape(b_fb)[:batch_size],
        out_rk.reshape(b_fb)[:batch_size],
    )


def _compute_local_monoid(
    x: jax.Array,
    weight: jax.Array,
    inv_temp: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool,
    use_pallas: bool,
    vmem_spill_threshold_bytes: int,
    k_lane: int,
    scale: float,
    soft_cap: float | None,
    with_gumbel: bool,
    seed0: jax.Array,
    seed1: jax.Array,
) -> ShardMonoid:
    """Dispatches local shard projection + monoid to Pallas or fused XLA."""
    # Local import breaks the pallas_kernel -> kernel circular import.
    from vllm_torchtpu.kernels.flash_nucleus.pallas_kernel import (
        flash_nucleus_shard_pallas,
        is_pallas_supported,
    )

    rows = x.shape[0]
    shard_vocab = weight.shape[1] if weight_transposed else weight.shape[0]
    logit_bytes = rows * shard_vocab * 4
    on_tpu = jax.default_backend() == "tpu"
    pallas_supported = is_pallas_supported(
        x.shape[1], shard_vocab, weight.dtype, x_dtype=x.dtype
    )
    if use_pallas and on_tpu and not pallas_supported:
        logger.warning_once(
            "FlashNucleus Pallas kernel does not support hidden=%d shard_vocab=%d "
            "x_dtype=%s weight_dtype=%s; falling back to XLA monoid (materializes "
            "shard logits in HBM).",
            x.shape[1],
            shard_vocab,
            x.dtype,
            weight.dtype,
        )
    use_pallas_now = (
        use_pallas
        and on_tpu
        and pallas_supported
        and (
            vmem_spill_threshold_bytes <= 0 or logit_bytes >= vmem_spill_threshold_bytes
        )
    )
    if use_pallas_now:
        return flash_nucleus_shard_pallas(
            x,
            weight,
            inv_temp,
            vocab_start,
            num_padding,
            weight_transposed=weight_transposed,
            keep_fp32_logits=keep_fp32_logits,
            k_lane=k_lane,
            scale=scale,
            soft_cap=soft_cap,
            with_gumbel=with_gumbel,
            seed0=seed0 if with_gumbel else None,
            seed1=seed1 if with_gumbel else None,
        )
    dims = (((1,), (0,)), ((), ())) if weight_transposed else (((1,), (1,)), ((), ()))
    z_local = _dot_lm_head(x, weight, dims)
    out_dtype = _resolve_logit_dtype(x.dtype, weight.dtype, keep_fp32_logits)
    z_local = _apply_logit_postprocess(
        z_local, out_dtype=out_dtype, scale=scale, soft_cap=soft_cap
    )
    return flash_nucleus_shard_xla(
        z_local,
        inv_temp,
        vocab_start,
        num_padding,
        k_lane=k_lane,
        with_gumbel=with_gumbel,
        seed0=seed0 if with_gumbel else None,
        seed1=seed1 if with_gumbel else None,
    )


def _tp_merge_shard_monoid(
    monoid: ShardMonoid,
    *,
    tp_axis_name: str,
    tp_size: int,
    k_send: int,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Trims per-shard candidates, all-gathers across TP, and merges the monoid."""
    m_s, l_s, th_s, gid_s, cv_s, ci_s, gv_s, gi_s, gz_s = monoid
    rows = m_s.shape[0]
    if k_send < cv_s.shape[1]:
        neg_loc, si_loc = lax.sort_key_val(-cv_s, ci_s, dimension=-1, is_stable=True)
        sv_loc = -neg_loc
        th_send = jnp.maximum(th_s, sv_loc[:, k_send])
        send_v = sv_loc[:, :k_send]
        send_i = si_loc[:, :k_send]
    else:
        th_send = th_s
        send_v = cv_s[:, :k_send]
        send_i = ci_s[:, :k_send]

    payload = jnp.concatenate(
        [
            lax.bitcast_convert_type(m_s[:, None], jnp.int32),
            lax.bitcast_convert_type(l_s[:, None], jnp.int32),
            lax.bitcast_convert_type(th_send[:, None], jnp.int32),
            gid_s[:, None],
            lax.bitcast_convert_type(gv_s[:, None], jnp.int32),
            gi_s[:, None],
            lax.bitcast_convert_type(gz_s[:, None], jnp.int32),
            lax.bitcast_convert_type(send_v, jnp.int32),
            send_i,
        ],
        axis=-1,
    )
    gathered = lax.all_gather(payload, axis_name=tp_axis_name, axis=1, tiled=False)
    m_all = lax.bitcast_convert_type(gathered[:, :, 0], jnp.float32)
    l_all = lax.bitcast_convert_type(gathered[:, :, 1], jnp.float32)
    th_all = lax.bitcast_convert_type(gathered[:, :, 2], jnp.float32)
    gid_all = gathered[:, :, 3]
    gv_all = lax.bitcast_convert_type(gathered[:, :, 4], jnp.float32)
    gi_all = gathered[:, :, 5]
    gz_all = lax.bitcast_convert_type(gathered[:, :, 6], jnp.float32)
    cv_all = lax.bitcast_convert_type(
        gathered[:, :, 7 : 7 + k_send].reshape(rows, tp_size * k_send),
        jnp.float32,
    )
    ci_all = gathered[:, :, 7 + k_send :].reshape(rows, tp_size * k_send)

    m_star = jnp.max(m_all, axis=-1)
    l_star = jnp.sum(
        jnp.where(
            l_all > 0.0,
            l_all * jnp.exp2((m_all - m_star[:, None]) * LOG2E),
            jnp.float32(0.0),
        ),
        axis=-1,
    )
    l_star = jnp.maximum(l_star, jnp.float32(1e-30))
    theta_glob = jnp.max(th_all, axis=-1)
    greedy_id = jnp.min(
        jnp.where(m_all == m_star[:, None], gid_all, jnp.int32(INT32_MAX)),
        axis=-1,
    )
    gumbel_rank = jnp.argmax(gv_all, axis=-1)
    rows_iota = jnp.arange(rows)
    gumbel_win = gi_all[rows_iota, gumbel_rank]
    gumbel_z = gz_all[rows_iota, gumbel_rank]
    return m_star, l_star, theta_glob, greedy_id, cv_all, ci_all, gumbel_win, gumbel_z


def flash_nucleus_exact(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool = False,
    use_pallas: bool = True,
    vmem_spill_threshold_bytes: int = 0,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
    tp_axis_name: str | None = None,
    tp_size: int = 1,
    k_send: int = 0,
    need_rank: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unified single-shard (``tp_axis_name=None``) and SPMD TP exact sampler.

    Returns ``(tokens [B] int32, cert [B] bool, log_probs [B] float32,
    ranks [B] int32)``. Rows where ``need_rank`` is True also compute exact
    1-based inclusive ``selected_token_ranks`` without resampling already
    certified tokens.
    """
    if tp_axis_name is not None:
        assert 1 <= k_send <= k_lane * LANE_WIDTH, (
            f"k_send={k_send} must lie in [1, {k_lane * LANE_WIDTH}]"
        )
    is_greedy = temperatures <= SAMPLING_EPS
    inv_temp = jnp.where(is_greedy, jnp.float32(1.0), jnp.float32(1.0) / temperatures)
    shard_vocab = weight.shape[1] if weight_transposed else weight.shape[0]
    valid_local = jnp.int32(shard_vocab) - num_padding.astype(jnp.int32).reshape(())
    total_vocab = (
        lax.psum(valid_local, axis_name=tp_axis_name)
        if tp_axis_name is not None
        else valid_local
    )
    monoid = _compute_local_monoid(
        x,
        weight,
        inv_temp,
        vocab_start,
        num_padding,
        weight_transposed=weight_transposed,
        keep_fp32_logits=keep_fp32_logits,
        use_pallas=use_pallas,
        vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
        k_lane=k_lane,
        scale=scale,
        soft_cap=soft_cap,
        with_gumbel=with_gumbel,
        seed0=seed0,
        seed1=seed1,
    )
    if tp_axis_name is not None:
        m_star, l_star, th_glob, greedy_id, cv_all, ci_all, gumbel_win, gumbel_z = (
            _tp_merge_shard_monoid(
                monoid, tp_axis_name=tp_axis_name, tp_size=tp_size, k_send=k_send
            )
        )
    else:
        m_star, l_star, th_glob, greedy_id, cv_all, ci_all, _, gumbel_win, gumbel_z = (
            monoid
        )

    fast_tok, cert, fast_lp, fast_rank, rank_exact = _sample_from_monoid_with_rank(
        m_star,
        l_star,
        th_glob,
        greedy_id,
        cv_all,
        ci_all,
        gumbel_win,
        temperatures,
        top_k,
        top_p,
        u_cand,
        has_gumbel=with_gumbel,
        gumbel_z=gumbel_z if with_gumbel else None,
        total_vocab=total_vocab,
    )
    skip_fallback = (
        cert
        if need_rank is None
        else cert & ((~need_rank.astype(jnp.bool_)) | rank_exact)
    )
    tokens, log_probs, ranks = lax.cond(
        jnp.all(skip_fallback),
        lambda _: (fast_tok, fast_lp, fast_rank),
        lambda _: _exact_microbatched_fallback(
            x,
            weight,
            temperatures,
            top_k,
            top_p,
            seed0,
            seed1,
            vocab_start,
            num_padding,
            fast_tok,
            fast_lp,
            fast_rank,
            cert,
            skip_fallback,
            weight_transposed=weight_transposed,
            keep_fp32_logits=keep_fp32_logits,
            scale=scale,
            soft_cap=soft_cap,
            tp_axis_name=tp_axis_name,
        ),
        None,
    )
    return tokens, cert, log_probs, ranks


def flash_nucleus_single_shard_exact(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    num_padding: jax.Array,
    *,
    weight_transposed: bool,
    keep_fp32_logits: bool = False,
    use_pallas: bool = True,
    vmem_spill_threshold_bytes: int = 0,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-shard (``TP=1``) FlashNucleus with micro-batched exact fallback."""
    tokens, cert, log_probs, _ = flash_nucleus_exact(
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        jnp.int32(0),
        num_padding,
        weight_transposed=weight_transposed,
        keep_fp32_logits=keep_fp32_logits,
        use_pallas=use_pallas,
        vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
        k_lane=k_lane,
        scale=scale,
        soft_cap=soft_cap,
        with_gumbel=with_gumbel,
        tp_axis_name=None,
        tp_size=1,
        k_send=0,
    )
    return tokens, cert, log_probs


def flash_nucleus_tp_shard_exact(
    x: jax.Array,
    weight: jax.Array,
    temperatures: jax.Array,
    top_k: jax.Array,
    top_p: jax.Array,
    u_cand: jax.Array,
    seed0: jax.Array,
    seed1: jax.Array,
    vocab_start: jax.Array,
    num_padding: jax.Array,
    *,
    tp_axis_name: str,
    tp_size: int,
    k_send: int,
    weight_transposed: bool,
    keep_fp32_logits: bool = False,
    use_pallas: bool = True,
    vmem_spill_threshold_bytes: int = 0,
    k_lane: int = DEFAULT_K_LANE,
    scale: float = 1.0,
    soft_cap: float | None = None,
    with_gumbel: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """SPMD ``TP > 1`` FlashNucleus body (run inside ``jax.shard_map``)."""
    assert 1 <= k_send <= k_lane * LANE_WIDTH, (
        f"k_send={k_send} must lie in [1, {k_lane * LANE_WIDTH}]"
    )
    tokens, cert, log_probs, _ = flash_nucleus_exact(
        x,
        weight,
        temperatures,
        top_k,
        top_p,
        u_cand,
        seed0,
        seed1,
        vocab_start,
        num_padding,
        weight_transposed=weight_transposed,
        keep_fp32_logits=keep_fp32_logits,
        use_pallas=use_pallas,
        vmem_spill_threshold_bytes=vmem_spill_threshold_bytes,
        k_lane=k_lane,
        scale=scale,
        soft_cap=soft_cap,
        with_gumbel=with_gumbel,
        tp_axis_name=tp_axis_name,
        tp_size=tp_size,
        k_send=k_send,
    )
    return tokens, cert, log_probs
