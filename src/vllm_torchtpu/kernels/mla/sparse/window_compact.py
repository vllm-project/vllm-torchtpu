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
"""Compact contiguous-window SWA-128 fast path for unified 576B SparseCore KV.

Handles single-request full 1024-token prefill chunks with causal sliding
window W=128 over a unified FP8 (512 NoPE + 64 RoPE) SparseCore KV cache.
All non-matching shapes, dtypes, scales, or dynamic batch layouts fall back
to the general gather-based sparse MLA path without modifying cache semantics.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NOPE_DIM = 512
_ROPE_DIM = 64
_NUM_HEADS = 64
_HEADS_LOG2 = _NUM_HEADS.bit_length() - 1
_PAGE_SIZE = 1024
_WINDOW_SIZE = 128
_TOKENS_FAST = 1024
_PADDED_KEYS = _TOKENS_FAST + 2 * _WINDOW_SIZE
_QUERY_TILE = 64
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_GLM54_LOOP1_SM_SCALE = 0.0625
_PHYSICAL_ROWS_PER_PAGE = 1152
_PHYSICAL_WORDS_PER_ROW = 128
_WORDS_PER_TOKEN = 144
_GROUP_TOKENS = 8
_GROUP_PHYSICAL_ROWS = 9
# 127 historical tokens can span at most 17 8-token groups for any alignment.
_MAX_HISTORY_GROUPS = 17


def _fetch_history_fp8(
    kv_cache: jax.Array,
    block_table_2d: jax.Array,
    prefix_lens: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Read up to 127 prior FP8 tokens per sequence using contiguous 8-row groups."""
    batch = prefix_lens.shape[0]
    pos = prefix_lens[:, None] + jnp.arange(1 - _WINDOW_SIZE, 0, dtype=jnp.int32)
    first_group = jnp.maximum(pos[:, :1], 0) // _GROUP_TOKENS
    last_group = jnp.maximum(prefix_lens[:, None] - 1, 0) // _GROUP_TOKENS
    groups = jnp.minimum(
        first_group + jnp.arange(_MAX_HISTORY_GROUPS, dtype=jnp.int32),
        last_group,
    )
    groups_per_page = _PAGE_SIZE // _GROUP_TOKENS
    pages = block_table_2d[jnp.arange(batch)[:, None], groups // groups_per_page]
    row_start = (groups % groups_per_page) * _GROUP_PHYSICAL_ROWS
    rows = kv_cache[
        pages[..., None],
        row_start[..., None] + jnp.arange(_GROUP_PHYSICAL_ROWS, dtype=jnp.int32),
    ]
    packed = rows.reshape(batch, _MAX_HISTORY_GROUPS * _GROUP_TOKENS, _WORDS_PER_TOKEN)
    local_idx = jnp.maximum(pos, 0) - first_group * _GROUP_TOKENS
    words = packed[jnp.arange(batch)[:, None], local_idx]
    words = jnp.where(pos[..., None] >= 0, words, jnp.uint32(0))

    def _unpack_fp8(part: jax.Array) -> jax.Array:
        bands = [(part >> (8 * i)).astype(jnp.uint8) for i in range(4)]
        return jax.lax.bitcast_convert_type(
            jnp.concatenate(bands, axis=-1), jnp.float8_e4m3fn
        )

    return _unpack_fp8(words[..., :128]), _unpack_fp8(words[..., 128:])


def _fused_swa128_pallas(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    hist_nope: jax.Array,
    hist_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    prefix_lens: jax.Array,
    *,
    sm_scale: float,
) -> tuple[jax.Array, jax.Array]:
    """Fused 2-stage (128+128) Pallas causal SWA-128 kernel in TPU VMEM.

    Keeps all active keys (127 history + 1024 incoming, zero-padded to
    ``_PADDED_KEYS`` rows) resident in VMEM as BF16 and computes QK, causal
    SWA-128 masking, exp2 softmax, FP32 LSE, and PV per 64-token query block
    without materializing logits or probabilities in HBM. Empty-window rows
    (all ``-inf`` logits) deterministically produce ``lse = -inf`` and
    ``out = 0.0`` without ``NaN``.
    """
    assert _NUM_HEADS == (1 << _HEADS_LOG2)
    num_tokens = ql_nope.shape[0]
    bq = _QUERY_TILE
    # Layout: [0..126] = history (prefix-127..prefix-1), [127..1150] = incoming
    # tokens [0..1023], [1151.._PADDED_KEYS-1] = zero tail so [q0 : q0 + 2*W]
    # stays strictly in bounds for every query tile.
    pad_tail = _PADDED_KEYS - (_WINDOW_SIZE - 1 + num_tokens)
    k_nope_all = jnp.concatenate(
        (
            hist_nope[0].astype(jnp.bfloat16),
            kv_c_normed.astype(jnp.bfloat16),
            jnp.zeros((pad_tail, _NOPE_DIM), dtype=jnp.bfloat16),
        ),
        axis=0,
    )
    k_rope_all = jnp.concatenate(
        (
            hist_rope[0].astype(jnp.bfloat16),
            k_pe.astype(jnp.bfloat16),
            jnp.zeros((pad_tail, _ROPE_DIM), dtype=jnp.bfloat16),
        ),
        axis=0,
    )
    scale_log2 = float(sm_scale * _LOG2E)

    def _kernel(prefix_ref, qn_ref, qr_ref, kn_ref, kr_ref, o_ref, lse_ref):
        q0 = pl.program_id(0) * bq
        prefix = prefix_ref[0]
        qn = qn_ref[...].reshape(bq * _NUM_HEADS, _NOPE_DIM)
        qr = qr_ref[...].reshape(bq * _NUM_HEADS, _ROPE_DIM)

        kn0 = kn_ref[pl.ds(q0, _WINDOW_SIZE), :]
        kr0 = kr_ref[pl.ds(q0, _WINDOW_SIZE), :]
        kn1 = kn_ref[pl.ds(q0 + _WINDOW_SIZE, _WINDOW_SIZE), :]
        kr1 = kr_ref[pl.ds(q0 + _WINDOW_SIZE, _WINDOW_SIZE), :]

        row_t = lax.shift_right_logical(
            lax.broadcasted_iota(jnp.int32, (bq * _NUM_HEADS, _WINDOW_SIZE), 0),
            jnp.int32(_HEADS_LOG2),
        )
        col0 = lax.broadcasted_iota(jnp.int32, (bq * _NUM_HEADS, _WINDOW_SIZE), 1)
        col1 = col0 + _WINDOW_SIZE
        qk_dims = (((1,), (1,)), ((), ()))
        pv_dims = (((1,), (0,)), ((), ()))
        scale_f32 = jnp.float32(scale_log2)

        s0 = (
            lax.dot_general(qn, kn0, qk_dims, preferred_element_type=jnp.float32)
            + lax.dot_general(qr, kr0, qk_dims, preferred_element_type=jnp.float32)
        ) * scale_f32
        s0 = jnp.where(
            (col0 >= row_t) & (prefix + q0 + col0 >= _WINDOW_SIZE - 1),
            s0,
            jnp.float32(-jnp.inf),
        )

        s1 = (
            lax.dot_general(qn, kn1, qk_dims, preferred_element_type=jnp.float32)
            + lax.dot_general(qr, kr1, qk_dims, preferred_element_type=jnp.float32)
        ) * scale_f32
        s1 = jnp.where(
            (col1 < row_t + _WINDOW_SIZE) & (prefix + q0 + col1 >= _WINDOW_SIZE - 1),
            s1,
            jnp.float32(-jnp.inf),
        )

        m = jnp.maximum(
            jnp.max(s0, axis=-1, keepdims=True), jnp.max(s1, axis=-1, keepdims=True)
        )
        has_valid = ~jnp.isneginf(m)
        safe_m = jnp.where(has_valid, m, jnp.float32(0.0))
        p0 = jnp.where(has_valid, jnp.exp2(s0 - safe_m), jnp.float32(0.0))
        p1 = jnp.where(has_valid, jnp.exp2(s1 - safe_m), jnp.float32(0.0))
        denom = jnp.sum(p0, axis=-1, keepdims=True) + jnp.sum(
            p1, axis=-1, keepdims=True
        )
        denom_pos = denom > jnp.float32(0.0)
        safe_denom = jnp.where(denom_pos, denom, jnp.float32(1.0))
        lse = jnp.where(
            has_valid & denom_pos,
            (safe_m + jnp.log2(safe_denom)) * jnp.float32(_LN2),
            jnp.float32(-jnp.inf),
        )
        lse_ref[...] = lse.reshape(bq, _NUM_HEADS)
        inv_denom = jnp.where(
            denom_pos, pltpu.reciprocal(safe_denom, approx=True), jnp.float32(0.0)
        )
        pv = lax.dot_general(
            (p0 * inv_denom).astype(jnp.bfloat16),
            kn0,
            pv_dims,
            preferred_element_type=jnp.float32,
        ) + lax.dot_general(
            (p1 * inv_denom).astype(jnp.bfloat16),
            kn1,
            pv_dims,
            preferred_element_type=jnp.float32,
        )
        o_ref[...] = pv.astype(jnp.bfloat16).reshape(bq, _NUM_HEADS, _NOPE_DIM)

    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_tokens, _NUM_HEADS, _NOPE_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_tokens, _NUM_HEADS), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_tokens // bq,),
            in_specs=[
                pl.BlockSpec((bq, _NUM_HEADS, _NOPE_DIM), lambda g, _p: (g, 0, 0)),
                pl.BlockSpec((bq, _NUM_HEADS, _ROPE_DIM), lambda g, _p: (g, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=(
                pl.BlockSpec((bq, _NUM_HEADS, _NOPE_DIM), lambda g, _p: (g, 0, 0)),
                pl.BlockSpec((bq, _NUM_HEADS), lambda g, _p: (g, 0)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            disable_bounds_checks=True,
        ),
        name="compact_swa128_pallas",
    )(prefix_lens.astype(jnp.int32), ql_nope, q_pe, k_nope_all, k_rope_all)


def _compact_swa128_stripe_jax(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    hist_nope: jax.Array,
    hist_rope: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    prefix_lens: jax.Array,
    *,
    sm_scale: float,
    query_tile: int = _QUERY_TILE,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX BF16 reference implementation for causal SWA-128 attention."""
    num_tokens = ql_nope.shape[0]
    batch = 1
    num_groups = num_tokens // query_tile
    k_count = _WINDOW_SIZE - 1 + query_tile
    stripe_ids = jnp.arange(num_groups, dtype=jnp.int32)[
        :, None
    ] * query_tile + jnp.arange(k_count, dtype=jnp.int32)

    def _gather_stripe_keys(past: jax.Array, incoming: jax.Array) -> jax.Array:
        current = incoming.reshape(batch, num_tokens, -1)
        seqs = jnp.concatenate((past, current), axis=1)
        all_blocks = seqs[:, stripe_ids, :].reshape(batch * num_groups, k_count, -1)
        return all_blocks.astype(jnp.bfloat16)

    k_nope = _gather_stripe_keys(hist_nope, kv_c_normed)
    k_rope = _gather_stripe_keys(hist_rope, k_pe)

    def _qk_scores(query: jax.Array, key: jax.Array) -> jax.Array:
        q_2d = query.reshape(batch * num_groups, query_tile * _NUM_HEADS, -1)
        return jnp.matmul(
            q_2d, key.swapaxes(-1, -2), preferred_element_type=jnp.float32
        )

    logits = (_qk_scores(ql_nope, k_nope) + _qk_scores(q_pe, k_rope)) * jnp.float32(
        sm_scale
    )
    logits = logits.reshape(batch, num_groups, query_tile, _NUM_HEADS, k_count)

    key_pos = jnp.arange(k_count, dtype=jnp.int32)[None, :]
    q_pos = jnp.arange(query_tile, dtype=jnp.int32)[:, None]
    causal = (key_pos >= q_pos) & (key_pos < q_pos + _WINDOW_SIZE)
    valid_key = (prefix_lens[:, None, None] + stripe_ids[None, :, :]) >= (
        _WINDOW_SIZE - 1
    )
    mask = causal[None, None, :, :] & valid_key[:, :, None, :]

    logits = jnp.where(mask[:, :, :, None, :], logits, jnp.float32(-jnp.inf))
    max_logits = logits.max(axis=-1, keepdims=True)
    has_valid = ~jnp.isneginf(max_logits)
    safe_max = jnp.where(has_valid, max_logits, jnp.float32(0.0))
    exp_scores = jnp.where(has_valid, jnp.exp(logits - safe_max), jnp.float32(0.0))
    denom = exp_scores.sum(axis=-1, keepdims=True)
    denom_pos = denom > jnp.float32(0.0)
    safe_denom = jnp.where(denom_pos, denom, jnp.float32(1.0))
    lse = (
        jnp.where(
            has_valid & denom_pos,
            safe_max + jnp.log(safe_denom),
            jnp.float32(-jnp.inf),
        )
        .reshape(num_tokens, _NUM_HEADS)
        .astype(jnp.float32)
    )
    probs = (
        jnp.where(denom_pos, exp_scores / safe_denom, jnp.float32(0.0))
        .reshape(batch * num_groups, query_tile * _NUM_HEADS, k_count)
        .astype(jnp.bfloat16)
    )
    out = (
        jnp.matmul(probs, k_nope)
        .reshape(num_tokens, _NUM_HEADS, _NOPE_DIM)
        .astype(jnp.bfloat16)
    )
    return out, lse


def compact_swa128_stripe(
    kv_cache: jax.Array,
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    *,
    sm_scale: float,
    query_tile: int = _QUERY_TILE,
) -> tuple[jax.Array, jax.Array]:
    """Compute causal SWA-128 attention and FP32 LSE over 64-row query stripes."""
    num_tokens = ql_nope.shape[0]
    batch = 1
    prefix_lens = seq_lens[:batch] - num_tokens
    block_table_2d = block_tables.reshape((seq_lens.shape[0], -1))
    hist_nope, hist_rope = _fetch_history_fp8(kv_cache, block_table_2d, prefix_lens)
    if (
        jax.default_backend() == "tpu"
        and query_tile == _QUERY_TILE
        and ql_nope.shape == (_TOKENS_FAST, _NUM_HEADS, _NOPE_DIM)
        and q_pe.shape == (_TOKENS_FAST, _NUM_HEADS, _ROPE_DIM)
        and ql_nope.dtype == jnp.bfloat16
        and q_pe.dtype == jnp.bfloat16
        and kv_c_normed.shape == (_TOKENS_FAST, _NOPE_DIM)
        and k_pe.shape == (_TOKENS_FAST, _ROPE_DIM)
    ):
        return _fused_swa128_pallas(
            ql_nope,
            q_pe,
            hist_nope,
            hist_rope,
            kv_c_normed,
            k_pe,
            prefix_lens,
            sm_scale=sm_scale,
        )

    return _compact_swa128_stripe_jax(
        ql_nope,
        q_pe,
        hist_nope,
        hist_rope,
        kv_c_normed,
        k_pe,
        prefix_lens,
        sm_scale=sm_scale,
        query_tile=query_tile,
    )


def can_use_compact_swa128(
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    kv_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    page_size: int,
    window_size: int | None,
    skip_kv_update: bool,
    return_lse: bool,
    dequant_scale: float,
    sm_scale: float,
    dcp_size: int = 1,
) -> bool:
    """Static trace-time eligibility check (zero runtime cost on rejected shapes).

    Explicitly restricted to GLM-5.4 Loop1 single-rank replicated (DCP=1),
    SWA-128, unified 576B SparseCore KV cache (page_size=1024, T=1024).
    """
    if (
        dcp_size != 1
        or window_size != _WINDOW_SIZE
        or skip_kv_update
        or not return_lse
        or page_size != _PAGE_SIZE
        or dequant_scale != 1.0
        or not isinstance(sm_scale, (int, float))
        or not math.isfinite(sm_scale)
        or float(sm_scale) != _GLM54_LOOP1_SM_SCALE
    ):
        return False
    return (
        ql_nope.shape == (_TOKENS_FAST, _NUM_HEADS, _NOPE_DIM)
        and q_pe.shape == (_TOKENS_FAST, _NUM_HEADS, _ROPE_DIM)
        and kv_c_normed.shape == (_TOKENS_FAST, _NOPE_DIM)
        and k_pe.shape == (_TOKENS_FAST, _ROPE_DIM)
        and ql_nope.dtype == jnp.bfloat16
        and q_pe.dtype == jnp.bfloat16
        and kv_c_normed.dtype == jnp.float8_e4m3fn
        and k_pe.dtype == jnp.float8_e4m3fn
        and kv_cache.ndim == 3
        and kv_cache.shape[1:] == (_PHYSICAL_ROWS_PER_PAGE, _PHYSICAL_WORDS_PER_ROW)
        and kv_cache.dtype == jnp.uint32
        and seq_lens.ndim == 1
        and seq_lens.size > 0
        and block_tables.size > 0
        and block_tables.size % seq_lens.size == 0
        and query_start_loc.shape == (seq_lens.size + 1,)
        and request_distribution.shape == (3,)
    )


def compact_swa128_with_fallback(
    kv_cache: jax.Array,
    ql_nope: jax.Array,
    q_pe: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    write_fn: Callable[..., jax.Array] | None,
    fallback_fn: Callable[..., tuple[jax.Array, ...]],
    sm_scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Runtime-guarded dispatch returning ``(out, lse, updated_kv_cache)``.

    When ``write_fn`` is ``None``, the caller has already updated ``kv_cache``
    in place before entering ``lax.cond`` so the conditional returns only the
    small ``(out, lse)`` tensors and never forces XLA to materialize a
    conditional copy of the full KV pool.
    """
    num_pages_per_seq = block_tables.size // seq_lens.shape[0]
    max_valid_seq = num_pages_per_seq * _PAGE_SIZE
    expected_cu = (
        jnp.minimum(jnp.arange(query_start_loc.size, dtype=query_start_loc.dtype), 1)
        * _TOKENS_FAST
    )
    use_fast = (
        (request_distribution[-1] == 1)
        & jnp.all(query_start_loc == expected_cu)
        & (seq_lens[0] >= _TOKENS_FAST)
        & (seq_lens[0] <= max_valid_seq)
    )

    if write_fn is None:

        def _fast_attend_only(
            c: jax.Array,
            q: jax.Array,
            qr: jax.Array,
            x: jax.Array,
            xr: jax.Array,
            s: jax.Array,
            bt: jax.Array,
            _cu: jax.Array,
            _dist: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return compact_swa128_stripe(
                c,
                q,
                qr,
                x,
                xr,
                s,
                bt,
                sm_scale=sm_scale,
            )

        out, lse = jax.lax.cond(
            use_fast,
            _fast_attend_only,
            fallback_fn,
            kv_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        return out, lse, kv_cache

    def _fast_branch(
        c: jax.Array,
        q: jax.Array,
        qr: jax.Array,
        x: jax.Array,
        xr: jax.Array,
        s: jax.Array,
        bt: jax.Array,
        cu: jax.Array,
        _dist: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        updated_cache = write_fn(c, x, xr, s, bt, cu)
        out, lse = compact_swa128_stripe(
            updated_cache,
            q,
            qr,
            x,
            xr,
            s,
            bt,
            sm_scale=sm_scale,
        )
        return out, lse, updated_cache

    return jax.lax.cond(
        use_fast,
        _fast_branch,
        fallback_fn,
        kv_cache,
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
    )
