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
"""Sparse MLA prefill scheduling and compact SWA-128 unified KV dispatch."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes as md
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import tuned_block_sizes as tuning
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


@pytest.mark.parametrize("tokens,heads", [(1024, 64), (1024, 256), (16, 64)])
def test_unified_prefill_blocks(tokens, heads):
    q = jax.ShapeDtypeStruct((tokens, heads, D), jnp.bfloat16)
    pe = jax.ShapeDtypeStruct((tokens, heads, R), jnp.bfloat16)
    expected = (
        {"gather_and_attention_chunk_size": 128, "attention_kernel_batch_size": 8}
        if (tokens, heads) == (1024, 64)
        else {}
    )
    assert tuning.unified_prefill_blocks(q, pe, (tokens, 2048)) == expected
    assert not tuning.unified_prefill_blocks(q, pe, (tokens, 1024))


@pytest.mark.parametrize(
    "batch,topk,heads,width,q_bytes,expected",
    [
        (8, 2048, 64, 640, 2, True),
        (8, 2048, 256, 640, 2, False),
        (8, 2048, 64, 640, 4, False),
        (16, 2048, 64, 640, 2, False),
        (8, 4096, 64, 640, 2, False),
        (8, 2048, 64, 768, 2, False),
    ],
)
def test_independent_qk_envelope(batch, topk, heads, width, q_bytes, expected):
    independent = tuning.supports_independent_qk(
        batch_size=batch,
        topk=topk,
        num_q_heads=heads,
        head_dim=width,
        q_bytes=q_bytes,
    )
    assert independent is expected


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


def _sentinel_fallback(cache, q, *_):
    return jnp.zeros_like(q), jnp.full(q.shape[:2], -jnp.inf, jnp.float32), cache


def _compact(*args):
    return window_compact.compact_swa128_with_fallback(
        *args,
        write_fn=_cpu_write_unified,
        fallback_fn=_sentinel_fallback,
        sm_scale=SCALE,
    )


_run = jax.jit(_compact)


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
    for override in (
        {"window_size": 64},
        {"skip_kv_update": True},
        {"return_lse": False},
        {"dequant_scale": 0.5},
        {"page_size": 512},
        {"sm_scale": float("nan")},
        {"sm_scale": 0.125},
        {"dcp_size": 2},
    ):
        assert not window_compact.can_use_compact_swa128(
            q, qr, x, xr, cache, seq, table, cu, dist, **(base_kw | override)
        ), override


_FALLBACK_MODES = ("mixed", "short_tail", "empty", "seq_lt_1024", "seq_oob")


@pytest.mark.parametrize("mode", _FALLBACK_MODES)
def test_dynamic_guard_falls_back_cleanly(mode: str) -> None:
    _check_fallback(mode)


def _check_fallback(mode: str) -> None:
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

    out, lse, new_cache = _run(cache, q, qr, x, xr, seq, table, cu, dist)

    assert np.all(np.asarray(out, dtype=np.float32) == 0.0)
    assert np.isneginf(np.asarray(lse, dtype=np.float32)).all()
    assert np.array_equal(np.asarray(new_cache), cache)


def test_donate_argnums_preserves_cache_aliasing() -> None:
    _check_cache_aliasing()


def _check_cache_aliasing() -> None:
    cache, q, qr, x, xr, seq, table, cu, dist, _, _ = _make_single_req_case(
        61440, pages=8
    )

    run_donated = jax.jit(_compact, donate_argnums=(0,))
    compiled = run_donated.lower(cache, q, qr, x, xr, seq, table, cu, dist).compile()
    hlo = compiled.as_text()
    assert "input_output_alias" in hlo
    out, lse, new_cache = compiled(jnp.array(cache), q, qr, x, xr, seq, table, cu, dist)
    assert np.isfinite(np.asarray(out, dtype=np.float32)).all()
    assert np.isfinite(np.asarray(lse, dtype=np.float32)).all()
    assert new_cache.shape == cache.shape


def _run_empty_window_and_entry_guard_checks() -> None:
    """Shared checks for all--inf empty windows and entry-guard fallbacks."""
    cache, q, qr, x, xr, seq, table, _, _, _, _ = _make_single_req_case(
        61440, seed=6123, pages=8
    )

    @jax.jit
    def _stripe(c, q_, qr_, x_, xr_, s_, bt_):
        return window_compact.compact_swa128_stripe(
            c, q_, qr_, x_, xr_, s_, bt_, sm_scale=SCALE
        )

    @jax.jit
    def _stripe_jax(c, q_, qr_, x_, xr_, s_, bt_):
        prefix_lens = s_[:1] - q_.shape[0]
        bt_2d = bt_.reshape((s_.shape[0], -1))
        hn, hr = window_compact._fetch_history_fp8(c, bt_2d, prefix_lens)
        return window_compact._compact_swa128_stripe_jax(
            q_, qr_, hn, hr, x_, xr_, prefix_lens, sm_scale=SCALE
        )

    # 1. All--inf empty window (seq_len=0 -> prefix=-1024): lse=-inf, out=0, no NaN.
    seq_zero = np.zeros_like(seq)
    out0, lse0 = _stripe(cache, q, qr, x, xr, seq_zero, table)
    out0_np = np.asarray(out0, dtype=np.float32)
    lse0_np = np.asarray(lse0, dtype=np.float32)
    assert not np.isnan(out0_np).any() and not np.isnan(lse0_np).any()
    assert np.all(out0_np == 0.0)
    assert np.isneginf(lse0_np).all()

    # 2. Partial empty window (seq_len=512 -> prefix=-512): first 512 rows empty,
    # remaining 512 rows finite and matching the pure-JAX BF16 reference.
    seq_half = seq_zero.copy()
    seq_half[0] = 512
    out_h, lse_h = _stripe(cache, q, qr, x, xr, seq_half, table)
    ref_out_h, ref_lse_h = _stripe_jax(cache, q, qr, x, xr, seq_half, table)
    out_h_np = np.asarray(out_h, dtype=np.float32)
    lse_h_np = np.asarray(lse_h, dtype=np.float32)
    ref_out_h_np = np.asarray(ref_out_h, dtype=np.float32)
    ref_lse_h_np = np.asarray(ref_lse_h, dtype=np.float32)
    assert not np.isnan(out_h_np).any() and not np.isnan(lse_h_np).any()
    assert np.all(out_h_np[:512] == 0.0)
    assert np.isneginf(lse_h_np[:512]).all()
    assert np.isfinite(out_h_np[512:]).all() and np.isfinite(lse_h_np[512:]).all()
    rel_l2 = np.linalg.norm(out_h_np[512:] - ref_out_h_np[512:]) / max(
        np.linalg.norm(ref_out_h_np[512:]), 1e-9
    )
    lse_max = float(np.max(np.abs(lse_h_np[512:] - ref_lse_h_np[512:])))
    assert rel_l2 < 1e-3, f"partial empty window rel_l2={rel_l2}"
    assert lse_max < 1e-4, f"partial empty window lse_max={lse_max}"

    # 3. Direct entry-guard fallbacks: FP32 queries and non-1024 token count must
    # safely fall back to the pure-JAX path rather than entering Pallas.
    q_f32 = q.astype(np.float32)
    qr_f32 = qr.astype(np.float32)
    out_f32, lse_f32 = _stripe(cache, q_f32, qr_f32, x, xr, seq, table)
    ref_out_f32, ref_lse_f32 = _stripe_jax(cache, q_f32, qr_f32, x, xr, seq, table)
    np.testing.assert_array_equal(np.asarray(out_f32), np.asarray(ref_out_f32))
    np.testing.assert_array_equal(np.asarray(lse_f32), np.asarray(ref_lse_f32))

    out_512, lse_512 = _stripe(cache, q[:512], qr[:512], x[:512], xr[:512], seq, table)
    ref_out_512, ref_lse_512 = _stripe_jax(
        cache, q[:512], qr[:512], x[:512], xr[:512], seq, table
    )
    np.testing.assert_array_equal(np.asarray(out_512), np.asarray(ref_out_512))
    np.testing.assert_array_equal(np.asarray(lse_512), np.asarray(ref_lse_512))


def test_compact_swa128_empty_window_and_entry_guards() -> None:
    _run_empty_window_and_entry_guard_checks()


@pytest.mark.tpu_test
@pytest.mark.parametrize("seq_len", [1024, 1031, 1151, 2048, 49199, 61440, 1048576])
def test_fused_swa128_pallas_tpu_parity(seq_len: int) -> None:
    """Verify TPU _fused_swa128_pallas against pure-JAX BF16 and dense FP32."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    cache, q, qr, x, xr, seq, table, cu, dist, old, table_row = _make_single_req_case(
        seq_len, seed=7126 + (seq_len % 97), pages=16
    )
    exp_cache, exp_out, exp_lse = _dense_fp32_reference(
        old, q, qr, x, xr, seq_len, table_row, SCALE
    )

    @jax.jit
    def _run_jax_ref(c, q_, qr_, x_, xr_, s_, bt_, cu_):
        updated = _cpu_write_unified(c, x_, xr_, s_, bt_, cu_)
        prefix_lens = s_[:1] - q_.shape[0]
        bt_2d = bt_.reshape((s_.shape[0], -1))
        hn, hr = window_compact._fetch_history_fp8(updated, bt_2d, prefix_lens)
        return window_compact._compact_swa128_stripe_jax(
            q_, qr_, hn, hr, x_, xr_, prefix_lens, sm_scale=SCALE
        )

    out, lse, new_cache = _run(cache, q, qr, x, xr, seq, table, cu, dist)
    jax_out, jax_lse = _run_jax_ref(cache, q, qr, x, xr, seq, table, cu)

    out_f32 = np.asarray(out, dtype=np.float32)
    lse_f32 = np.asarray(lse, dtype=np.float32)
    jax_out_f32 = np.asarray(jax_out, dtype=np.float32)
    jax_lse_f32 = np.asarray(jax_lse, dtype=np.float32)

    assert np.array_equal(np.asarray(new_cache), exp_cache)
    assert np.isfinite(out_f32).all() and np.isfinite(lse_f32).all()

    # Tight parity against the pure-JAX BF16 reference path.
    rel_l2_jax = np.linalg.norm(out_f32 - jax_out_f32) / max(
        np.linalg.norm(jax_out_f32), 1e-9
    )
    lse_diff_jax = float(np.max(np.abs(lse_f32 - jax_lse_f32)))
    assert rel_l2_jax < 1e-3, f"seq_len={seq_len}: rel_l2_jax={rel_l2_jax}"
    assert lse_diff_jax < 1e-4, f"seq_len={seq_len}: lse_diff_jax={lse_diff_jax}"

    # Parity against the dense FP32 golden reference.
    rel_l2_fp32 = np.linalg.norm(out_f32 - exp_out) / max(np.linalg.norm(exp_out), 1e-9)
    lse_diff_fp32 = float(np.max(np.abs(lse_f32 - exp_lse)))
    assert rel_l2_fp32 < 0.015, f"seq_len={seq_len}: rel_l2_fp32={rel_l2_fp32}"
    assert lse_diff_fp32 < 0.03, f"seq_len={seq_len}: lse_diff_fp32={lse_diff_fp32}"


@pytest.mark.tpu_test
def test_fused_swa128_pallas_tpu_fallback_and_donation() -> None:
    """Verify lax.cond fallback modes and donate_argnums cache aliasing on TPU."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    for mode in _FALLBACK_MODES:
        _check_fallback(mode)
    _check_cache_aliasing()


@pytest.mark.tpu_test
def test_fused_swa128_pallas_tpu_empty_window_and_entry_guards() -> None:
    """Verify empty-window NaN-free behavior and entry guards on TPU."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    _run_empty_window_and_entry_guard_checks()


def _make_prior_arrays(
    seed: int = 9001, *, nan_poison_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    prior_out = (rng.standard_normal((PAGE, H, D), dtype=np.float32) * 0.5).astype(BF16)
    prior_lse = (rng.standard_normal((PAGE, H), dtype=np.float32) * 1.5 + 3.0).astype(
        np.float32
    )
    if nan_poison_mask is not None:
        prior_out = prior_out.copy()
        prior_lse = prior_lse.copy()
        prior_out[nan_poison_mask] = np.nan
        prior_lse[nan_poison_mask] = -np.inf
    return prior_out, prior_lse


@pytest.mark.parametrize("seq_len", [1024, 1031, 1151, 2048, 61440, 1048576])
def test_compact_swa128_prior_merge_parity(seq_len: int) -> None:
    """Inline prior merge matches Bank B + merge_attn_lse_pair_jax across alignments."""
    cache, q, qr, x, xr, seq, table, cu, dist, _, _ = _make_single_req_case(
        seq_len, seed=8100 + (seq_len % 97), pages=16
    )
    prior_out, prior_lse = _make_prior_arrays(seed=8200 + (seq_len % 97))

    @jax.jit
    def _run_separate(c, q_, qr_, x_, xr_, s_, bt_, cu_, d_, po_, pl_):
        win_out, win_lse, new_c = window_compact.compact_swa128_with_fallback(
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
        merged_out, merged_lse = window_compact.merge_attn_lse_pair_jax(
            po_, pl_, win_out, win_lse
        )
        return merged_out, merged_lse, new_c

    @jax.jit
    def _run_fused_lse(c, q_, qr_, x_, xr_, s_, bt_, cu_, d_, po_, pl_):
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
            prior=(po_, pl_),
            return_lse=True,
        )

    @jax.jit
    def _run_fused_nolse(c, q_, qr_, x_, xr_, s_, bt_, cu_, d_, po_, pl_):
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
            prior=(po_, pl_),
            return_lse=False,
        )

    ref_out, ref_lse, ref_cache = _run_separate(
        cache, q, qr, x, xr, seq, table, cu, dist, prior_out, prior_lse
    )
    got_out, got_lse, got_cache = _run_fused_lse(
        cache, q, qr, x, xr, seq, table, cu, dist, prior_out, prior_lse
    )
    got_out_nolse, got_cache_nolse = _run_fused_nolse(
        cache, q, qr, x, xr, seq, table, cu, dist, prior_out, prior_lse
    )

    assert np.array_equal(np.asarray(got_cache), np.asarray(ref_cache))
    assert np.array_equal(np.asarray(got_cache_nolse), np.asarray(ref_cache))
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(got_out_nolse))

    ref_out_f32 = np.asarray(ref_out, dtype=np.float32)
    got_out_f32 = np.asarray(got_out, dtype=np.float32)
    ref_lse_f32 = np.asarray(ref_lse, dtype=np.float32)
    got_lse_f32 = np.asarray(got_lse, dtype=np.float32)
    assert np.isfinite(got_out_f32).all() and np.isfinite(got_lse_f32).all()
    rel_l2 = np.linalg.norm(got_out_f32 - ref_out_f32) / max(
        np.linalg.norm(ref_out_f32), 1e-9
    )
    lse_max = float(np.max(np.abs(got_lse_f32 - ref_lse_f32)))
    assert rel_l2 < 5e-3, f"seq_len={seq_len}: rel_l2={rel_l2}"
    assert lse_max < 1e-4, f"seq_len={seq_len}: lse_max={lse_max}"


def _run_prior_edge_cases_check() -> None:
    """Verify all 4 bank-validity combinations and NaN-poison safety."""
    cache, q, qr, x, xr, seq, table, _, _, _, _ = _make_single_req_case(
        61440, seed=8301, pages=8
    )
    # seq_len=512 -> prefix=-512: rows [0, 512) have empty Bank B, rows
    # [512, 1024) have valid Bank B. Combine with Bank A across 4 quadrants:
    #   [0..255]:    Bank A empty (NaN-poisoned, -inf/NaN/-1e35), B empty
    #   [256..511]:  Bank A valid, B empty -> out=prior_out, lse=prior_lse
    #   [512..767]:  Bank A empty (NaN-poisoned, -inf/NaN/-1e35), B valid
    #   [768..1023]: Bank A valid, B valid -> exact merged
    seq_half = np.zeros_like(seq)
    seq_half[0] = 512

    empty_a = np.zeros((PAGE, H), dtype=bool)
    empty_a[:256, :] = True
    empty_a[512:768, :] = True
    prior_out, prior_lse = _make_prior_arrays(seed=8302, nan_poison_mask=empty_a)
    # Mix -inf, NaN, and <= -1e30 sentinels across empty Bank A rows.
    prior_lse[64:128, :] = np.nan
    prior_lse[128:256, :] = np.float32(-1e35)
    prior_lse[576:640, :] = np.nan
    prior_lse[640:768, :] = np.float32(-1e35)

    @jax.jit
    def _stripe_only(c, q_, qr_, x_, xr_, s_, bt_):
        return window_compact.compact_swa128_stripe(
            c,
            q_,
            qr_,
            x_,
            xr_,
            s_,
            bt_,
            sm_scale=SCALE,
            query_tile=window_compact._PRIOR_QUERY_TILE,
        )

    @jax.jit
    def _stripe_prior(c, q_, qr_, x_, xr_, s_, bt_, po_, pl_):
        return window_compact.compact_swa128_stripe(
            c, q_, qr_, x_, xr_, s_, bt_, sm_scale=SCALE, prior=(po_, pl_)
        )

    @jax.jit
    def _stripe_prior_nolse(c, q_, qr_, x_, xr_, s_, bt_, po_, pl_):
        return window_compact.compact_swa128_stripe(
            c,
            q_,
            qr_,
            x_,
            xr_,
            s_,
            bt_,
            sm_scale=SCALE,
            prior=(po_, pl_),
            return_lse=False,
        )

    win_out, win_lse = _stripe_only(cache, q, qr, x, xr, seq_half, table)
    ref_out, ref_lse = jax.jit(window_compact.merge_attn_lse_pair_jax)(
        prior_out, prior_lse, win_out, win_lse
    )
    got_out, got_lse = _stripe_prior(
        cache, q, qr, x, xr, seq_half, table, prior_out, prior_lse
    )
    got_out_nolse = _stripe_prior_nolse(
        cache, q, qr, x, xr, seq_half, table, prior_out, prior_lse
    )

    got_out_f32 = np.asarray(got_out, dtype=np.float32)
    got_lse_f32 = np.asarray(got_lse, dtype=np.float32)
    ref_out_f32 = np.asarray(ref_out, dtype=np.float32)
    ref_lse_f32 = np.asarray(ref_lse, dtype=np.float32)
    win_out_f32 = np.asarray(win_out, dtype=np.float32)
    win_lse_f32 = np.asarray(win_lse, dtype=np.float32)
    prior_out_f32 = np.asarray(prior_out, dtype=np.float32)

    assert not np.isnan(got_out_f32).any(), "NaN leaked into merged output"
    assert not np.isnan(got_lse_f32).any(), "NaN leaked into merged LSE"
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(got_out_nolse))

    # Quadrant 1: Both empty -> out=0, lse=-inf.
    assert np.all(got_out_f32[:256] == 0.0)
    assert np.isneginf(got_lse_f32[:256]).all()

    # Quadrant 2: Only Bank A valid -> matches prior_out and prior_lse.
    np.testing.assert_array_equal(got_out_f32[256:512], prior_out_f32[256:512])
    np.testing.assert_allclose(
        got_lse_f32[256:512], prior_lse[256:512], rtol=0, atol=1e-5
    )

    # Quadrant 3: Only Bank B valid (NaN-poisoned Bank A) -> matches Bank B.
    np.testing.assert_array_equal(got_out_f32[512:768], win_out_f32[512:768])
    np.testing.assert_allclose(
        got_lse_f32[512:768], win_lse_f32[512:768], rtol=0, atol=1e-5
    )

    # Quadrant 4: Both valid -> matches merge_attn_lse_pair_jax within BF16 rounding.
    rel_l2 = np.linalg.norm(got_out_f32[768:] - ref_out_f32[768:]) / max(
        np.linalg.norm(ref_out_f32[768:]), 1e-9
    )
    lse_max = float(np.max(np.abs(got_lse_f32[768:] - ref_lse_f32[768:])))
    assert rel_l2 < 5e-3, f"both-valid quadrant rel_l2={rel_l2}"
    assert lse_max < 1e-4, f"both-valid quadrant lse_max={lse_max}"


def test_compact_swa128_prior_edge_cases_and_fallback() -> None:
    _run_prior_edge_cases_check()

    cache, q, qr, x, xr, seq, table, cu, dist, _, _ = _make_single_req_case(61440)
    prior_out, prior_lse = _make_prior_arrays(seed=8303)
    base_kw = dict(
        page_size=1024,
        window_size=128,
        skip_kv_update=False,
        return_lse=False,
        dequant_scale=1.0,
        sm_scale=SCALE,
    )
    assert window_compact.can_use_compact_swa128(
        q,
        qr,
        x,
        xr,
        cache,
        seq,
        table,
        cu,
        dist,
        prior=(prior_out, prior_lse),
        **base_kw,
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
        prior=(prior_out.astype(np.float32), prior_lse),
        **base_kw,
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
        prior=(prior_out, prior_lse.astype(BF16)),
        **base_kw,
    )

    # Multi-request ragged batch triggers fallback_fn and merges with prior.
    cu_mixed = np.array([0, 128, 768, 896, 1024, 1024, 1024, 1024, 1024], np.int32)
    dist_mixed = np.array([0, 0, 4], np.int32)
    out_fb, new_cache = jax.jit(
        lambda *a: window_compact.compact_swa128_with_fallback(
            *a[:9],
            write_fn=_cpu_write_unified,
            fallback_fn=_sentinel_fallback,
            sm_scale=SCALE,
            prior=(a[9], a[10]),
            return_lse=False,
        )
    )(cache, q, qr, x, xr, seq, table, cu_mixed, dist_mixed, prior_out, prior_lse)
    # _sentinel_fallback returns (0, -inf), so merged output equals prior_out.
    np.testing.assert_array_equal(
        np.asarray(out_fb, dtype=np.float32), np.asarray(prior_out, dtype=np.float32)
    )
    assert np.array_equal(np.asarray(new_cache), cache)


@pytest.mark.tpu_test
def test_fused_swa128_pallas_prior_tpu_parity_and_hlo() -> None:
    """Verify TPU _fused_swa128_pallas(prior=...) parity, edge cases, and zero
    stablehlo.case in the compiled HLO graph."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    _run_prior_edge_cases_check()

    cache, q, qr, x, xr, seq, table, _, _, _, _ = _make_single_req_case(
        61440, seed=8401, pages=8
    )
    prior_out, prior_lse = _make_prior_arrays(seed=8402)

    @jax.jit
    def _fused_prior(c, q_, qr_, x_, xr_, s_, bt_, po_, pl_):
        return window_compact.compact_swa128_stripe(
            c,
            q_,
            qr_,
            x_,
            xr_,
            s_,
            bt_,
            sm_scale=SCALE,
            prior=(po_, pl_),
            return_lse=False,
        )

    lowered = _fused_prior.lower(cache, q, qr, x, xr, seq, table, prior_out, prior_lse)
    stablehlo_text = lowered.as_text()
    assert "stablehlo.case" not in stablehlo_text
    compiled = lowered.compile()
    hlo_text = compiled.as_text()
    assert "compact_swa128_prior_pallas" in hlo_text
    out = compiled(cache, q, qr, x, xr, seq, table, prior_out, prior_lse)
    assert np.isfinite(np.asarray(out, dtype=np.float32)).all()


@pytest.mark.tpu_test
def test_sparse_attention_from_gathered_kv_preserve_q_tpu() -> None:
    """Verify preserve_q=True matches preserve_q=False bit-for-bit without
    inserting an HBM copy on q when q has a downstream consumer."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU backend")
    from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla_kernel

    rng = np.random.default_rng(8501)
    tokens, topk, chunk = 256, 512, 128
    q_nope = jnp.asarray(rng.standard_normal((tokens, H, D)), dtype=BF16)
    q_pe = jnp.asarray(rng.standard_normal((tokens, H, R)), dtype=BF16)
    # Use finite FP8 bytes (< 0x70) packed as uint32 so scores stay finite.
    g_nope = tuple(
        jnp.asarray(
            rng.integers(0, 0x70, size=(chunk, topk, 512), dtype=np.uint8).view(
                np.uint32
            )
        )
        for _ in range(tokens // chunk)
    )
    g_rope = tuple(
        jnp.asarray(
            rng.integers(0, 0x70, size=(chunk, topk // 4, 512), dtype=np.uint8).view(
                np.uint32
            )
        )
        for _ in range(tokens // chunk)
    )
    kv_lens = jnp.full((tokens,), 256, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, tokens], dtype=jnp.int32)
    dist = jnp.array([0, 0, 1], dtype=jnp.int32)

    def _run(preserve_q: bool):
        def _fn(qn, qr, gn, gr, lens, cu, d):
            out, lse = sparse_mla_kernel.sparse_attention_from_gathered_kv(
                qn,
                gn,
                gr,
                lens,
                cu,
                d,
                sm_scale=SCALE,
                gather_and_attention_chunk_size=chunk,
                attention_kernel_batch_size=8,
                return_lse=True,
                cache_layout=sparse_mla_kernel.SPARSECORE_UNIFIED_CACHE_LAYOUT,
                q_pe=qr,
                lse_lane_dense=True,
                preserve_q=preserve_q,
            )
            return out, lse, jnp.sum(qn.astype(jnp.float32))

        return jax.jit(_fn)

    ref_out, ref_lse, ref_q_sum = _run(False)(
        q_nope, q_pe, g_nope, g_rope, kv_lens, cu_q_lens, dist
    )
    fn_pq = _run(True)
    compiled_pq = fn_pq.lower(
        q_nope, q_pe, g_nope, g_rope, kv_lens, cu_q_lens, dist
    ).compile()
    got_out, got_lse, got_q_sum = compiled_pq(
        q_nope, q_pe, g_nope, g_rope, kv_lens, cu_q_lens, dist
    )
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(ref_out))
    np.testing.assert_array_equal(np.asarray(got_lse), np.asarray(ref_lse))
    np.testing.assert_array_equal(np.asarray(got_q_sum), np.asarray(ref_q_sum))
    hlo_text = compiled_pq.as_text()
    assert "-pq0" in hlo_text and "-pq1" in hlo_text
    assert f"bf16[{tokens},{H},{D}]" in hlo_text
    assert f"bf16[{tokens},{H},{D}]" + "{2,1,0:T(8,128)(2,1)} copy(" not in hlo_text
