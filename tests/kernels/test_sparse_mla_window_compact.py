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
"""CPU unit and numerical tests for compact SWA-128 unified KV dispatch."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes as md
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import window_compact

PAGE = 1024
W = 128
H = 64
D = 512
R = 64
S = 8
SCALE = (192 + R) ** -0.5
FP8 = md.float8_e4m3fn
BF16 = md.bfloat16


def _pack_unified(x: np.ndarray) -> np.ndarray:
    def _words(part: np.ndarray) -> np.ndarray:
        bands = part.view(np.uint8).reshape(*part.shape[:-1], 4, -1)
        return np.ascontiguousarray(bands.swapaxes(-1, -2)).view("<u4")[..., 0]

    return np.concatenate([_words(x[..., :D]), _words(x[..., D:])], axis=-1)


def _cpu_write_unified(
    cache: jax.Array,
    kv_c_normed: jax.Array,
    k_pe: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
) -> jax.Array:
    """Pure-JAX scatter golden matching update_sparse_mla_unified_kv_cache."""
    num_tokens = kv_c_normed.shape[0]
    row_idx = jnp.arange(num_tokens, dtype=jnp.int32)
    req_idx = jnp.sum(row_idx[:, None] >= query_start_loc[None, 1:], axis=-1)
    req_idx = jnp.minimum(req_idx, seq_lens.shape[0] - 1)
    req_len = query_start_loc[req_idx + 1] - query_start_loc[req_idx]
    local_pos = row_idx - query_start_loc[req_idx]
    abs_pos = seq_lens[req_idx] - req_len + local_pos
    valid = row_idx < query_start_loc[-1]
    page_logical = jnp.where(valid, abs_pos // PAGE, 0)
    slot = jnp.where(valid, abs_pos % PAGE, 0)
    table_2d = block_tables.reshape((seq_lens.shape[0], -1))
    phys_page = jnp.where(valid, table_2d[req_idx, page_logical], 0)

    def _pack_jax(part: jax.Array) -> jax.Array:
        u8 = jax.lax.bitcast_convert_type(part, jnp.uint8).reshape(num_tokens, 4, -1)
        u32 = u8.astype(jnp.uint32)
        return u32[:, 0] | (u32[:, 1] << 8) | (u32[:, 2] << 16) | (u32[:, 3] << 24)

    words = jnp.concatenate([_pack_jax(kv_c_normed), _pack_jax(k_pe)], axis=-1)
    rows = cache.reshape(cache.shape[0], PAGE, 144)
    old_words = rows[phys_page, slot]
    updated = jnp.where(valid[:, None], words, old_words)
    return rows.at[phys_page, slot].set(updated).reshape(cache.shape)


def _dense_fp32_reference(
    old_fp8: np.ndarray,
    q: np.ndarray,
    qr: np.ndarray,
    x: np.ndarray,
    xr: np.ndarray,
    seq_len: int,
    table_row: np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP32 dense causal SWA-128 reference for single 1024-row request."""
    updated_fp8 = old_fp8.copy()
    prefix = seq_len - PAGE
    for i in range(PAGE):
        pos = prefix + i
        updated_fp8[table_row[pos // PAGE], pos % PAGE, :D] = x[i]
        updated_fp8[table_row[pos // PAGE], pos % PAGE, D:] = xr[i]
    expected_cache = _pack_unified(updated_fp8).reshape(old_fp8.shape[0], 1152, 128)

    # Gather prefix history [prefix-127, prefix) + incoming [prefix, seq_len)
    k_all = np.zeros((W - 1 + PAGE, D + R), dtype=np.float32)
    valid_all = np.zeros((W - 1 + PAGE,), dtype=bool)
    for idx in range(W - 1):
        pos = prefix - (W - 1) + idx
        if pos >= 0:
            k_all[idx] = updated_fp8[table_row[pos // PAGE], pos % PAGE].astype(
                np.float32
            )
            valid_all[idx] = True
    k_all[W - 1 :, :D] = x.astype(np.float32)
    k_all[W - 1 :, D:] = xr.astype(np.float32)
    valid_all[W - 1 :] = True

    qf = q.astype(np.float32)
    qrf = qr.astype(np.float32)
    out = np.zeros((PAGE, H, D), dtype=np.float32)
    lse = np.zeros((PAGE, H), dtype=np.float32)
    for i in range(PAGE):
        ks = k_all[i : i + W]
        vs = valid_all[i : i + W]
        logits = (qf[i] @ ks[:, :D].T + qrf[i] @ ks[:, D:].T) * scale
        logits = np.where(vs[None, :], logits, -np.inf)
        m = np.max(logits, axis=-1, keepdims=True)
        p = np.exp(logits - m)
        z = np.sum(p, axis=-1, keepdims=True)
        lse[i] = (m + np.log(z)).squeeze(-1)
        out[i] = (p / z) @ ks[:, :D]
    return expected_cache, out, lse


def _make_single_req_case(seq_len: int, *, seed: int = 5126, pages: int = 16):
    rng = np.random.default_rng(seed)
    width = 1024
    seq = np.zeros(S, np.int32)
    seq[0] = seq_len
    cu = np.full(S + 1, PAGE, np.int32)
    cu[0] = 0
    dist = np.array([0, 0, 1], np.int32)
    table = np.zeros((S, width), np.int32)
    first_page = max(0, seq_len - PAGE - W + 1) // PAGE
    last_page = (seq_len - 1) // PAGE
    chosen = rng.choice(
        np.arange(1, pages, dtype=np.int32),
        size=last_page - first_page + 1,
        replace=False,
    )
    table[0, first_page : last_page + 1] = chosen

    def _rand(shape, dtype):
        return (rng.standard_normal(shape, dtype=np.float32) * 0.65).astype(dtype)

    q = _rand((PAGE, H, D), BF16)
    qr = _rand((PAGE, H, R), BF16)
    kv = _rand((PAGE, D + R), FP8)
    old = _rand((pages, PAGE, D + R), FP8)
    cache = _pack_unified(old).reshape(pages, 1152, 128)
    return (
        cache,
        q,
        qr,
        kv[:, :D].copy(),
        kv[:, D:].copy(),
        seq,
        table.ravel(),
        cu,
        dist,
        old,
        table[0],
    )


@pytest.mark.parametrize(
    "seq_len",
    [1024, 1025, 1031, 1151, 1152, 2047, 2048, 2049, 49199, 61440, 91423, 1048576],
)
def test_compact_swa128_matches_dense_fp32_across_alignments(seq_len: int) -> None:
    cache, q, qr, x, xr, seq, table, cu, dist, old, table_row = _make_single_req_case(
        seq_len, seed=5126 + (seq_len % 97), pages=16
    )
    exp_cache, exp_out, exp_lse = _dense_fp32_reference(
        old, q, qr, x, xr, seq_len, table_row, SCALE
    )

    def _sentinel_fallback(c, q_, _qr, _x, _xr, _s, _bt, _cu, _d):
        return (
            jnp.zeros_like(q_),
            jnp.full(q_.shape[:2], -jnp.inf, dtype=jnp.float32),
            c,
        )

    @jax.jit
    def _run(c, q_, qr_, x_, xr_, s_, bt_, cu_, d_):
        return window_compact.compact_swa128_with_fallback(
            c,
            q_,
            qr_,
            x_,
            xr_,
            s_,
            bt_,
            cu_,
            d_,
            write_fn=_cpu_write_unified,
            fallback_fn=_sentinel_fallback,
            sm_scale=SCALE,
        )

    out, lse, new_cache = _run(cache, q, qr, x, xr, seq, table, cu, dist)
    out_f32 = np.asarray(out, dtype=np.float32)
    lse_f32 = np.asarray(lse, dtype=np.float32)
    cache_u32 = np.asarray(new_cache)

    assert np.array_equal(cache_u32, exp_cache)
    assert np.isfinite(out_f32).all() and np.isfinite(lse_f32).all()
    rel_l2 = np.linalg.norm(out_f32 - exp_out) / max(np.linalg.norm(exp_out), 1e-9)
    lse_max_abs = float(np.max(np.abs(lse_f32 - exp_lse)))
    assert rel_l2 < 0.015, f"seq_len={seq_len}: rel_l2={rel_l2}"
    assert lse_max_abs < 0.03, f"seq_len={seq_len}: lse_max_abs={lse_max_abs}"


def test_static_guard_rejects_d48_and_non_matching_configs() -> None:
    cache, q, qr, x, xr, seq, table, cu, dist, _, _ = _make_single_req_case(61440)
    base_kw = dict(
        page_size=1024,
        window_size=128,
        skip_kv_update=False,
        return_lse=True,
        dequant_scale=1.0,
        sm_scale=SCALE,
    )
    assert window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **base_kw
    )
    # D48 decode shape must be rejected at trace time (zero lax.cond overhead).
    assert not window_compact.can_use_compact_swa128(
        q[:48], qr[:48], x[:48], xr[:48], cache, seq, table, cu, dist, **base_kw
    )
    assert not window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **{**base_kw, "window_size": 64}
    )
    assert not window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **{**base_kw, "skip_kv_update": True}
    )
    assert not window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **{**base_kw, "return_lse": False}
    )
    assert not window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **{**base_kw, "dequant_scale": 0.5}
    )
    assert not window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **{**base_kw, "page_size": 512}
    )
    assert not window_compact.can_use_compact_swa128(
        q,
        qr,
        x,
        xr,
        cache,
        seq,
        table,
        cu,
        dist,
        **{**base_kw, "sm_scale": float("nan")},
    )
    assert not window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **{**base_kw, "sm_scale": 0.125}
    )
    assert not window_compact.can_use_compact_swa128(
        q, qr, x, xr, cache, seq, table, cu, dist, **{**base_kw, "dcp_size": 2}
    )


@pytest.mark.parametrize(
    "mode", ["mixed", "short_tail", "empty", "seq_lt_1024", "seq_oob"]
)
def test_dynamic_guard_falls_back_cleanly(mode: str) -> None:
    cache, q, qr, x, xr, seq, table, cu, dist, _, _ = _make_single_req_case(61440)
    if mode == "mixed":
        cu = np.array([0, 128, 768, 896, 1024, 1024, 1024, 1024, 1024], np.int32)
        dist = np.array([0, 0, 4], np.int32)
    elif mode == "short_tail":
        cu = np.full(S + 1, 961, np.int32)
        cu[0] = 0
    elif mode == "empty":
        cu = np.zeros(S + 1, np.int32)
        dist = np.array([0, 0, 0], np.int32)
    elif mode == "seq_lt_1024":
        seq = seq.copy()
        seq[0] = 512
    elif mode == "seq_oob":
        seq = seq.copy()
        seq[0] = 1024 * 1024 + 1

    def _sentinel_fallback(c, q_, _qr, _x, _xr, _s, _bt, _cu, _d):
        return (
            jnp.zeros_like(q_),
            jnp.full(q_.shape[:2], -jnp.inf, dtype=jnp.float32),
            c,
        )

    @jax.jit
    def _run(c, q_, qr_, x_, xr_, s_, bt_, cu_, d_):
        return window_compact.compact_swa128_with_fallback(
            c,
            q_,
            qr_,
            x_,
            xr_,
            s_,
            bt_,
            cu_,
            d_,
            write_fn=_cpu_write_unified,
            fallback_fn=_sentinel_fallback,
            sm_scale=SCALE,
        )

    out, lse, new_cache = _run(cache, q, qr, x, xr, seq, table, cu, dist)

    assert np.all(np.asarray(out, dtype=np.float32) == 0.0)
    assert np.isneginf(np.asarray(lse, dtype=np.float32)).all()
    assert np.array_equal(np.asarray(new_cache), cache)


def test_donate_argnums_preserves_cache_aliasing() -> None:
    cache, q, qr, x, xr, seq, table, cu, dist, _, _ = _make_single_req_case(
        61440, pages=8
    )

    def _sentinel_fallback(c, q_, _qr, _x, _xr, _s, _bt, _cu, _d):
        return (
            jnp.zeros_like(q_),
            jnp.full(q_.shape[:2], -jnp.inf, dtype=jnp.float32),
            c,
        )

    run_donated = jax.jit(
        lambda c, q_, qr_, x_, xr_, s_, bt_, cu_, d_: (
            window_compact.compact_swa128_with_fallback(
                c,
                q_,
                qr_,
                x_,
                xr_,
                s_,
                bt_,
                cu_,
                d_,
                write_fn=_cpu_write_unified,
                fallback_fn=_sentinel_fallback,
                sm_scale=SCALE,
            )
        ),
        donate_argnums=(0,),
    )
    compiled = run_donated.lower(cache, q, qr, x, xr, seq, table, cu, dist).compile()
    hlo = compiled.as_text()
    assert "input_output_alias" in hlo
    out, lse, new_cache = compiled(jnp.array(cache), q, qr, x, xr, seq, table, cu, dist)
    assert np.isfinite(np.asarray(out, dtype=np.float32)).all()
    assert np.isfinite(np.asarray(lse, dtype=np.float32)).all()
    assert new_cache.shape == cache.shape
