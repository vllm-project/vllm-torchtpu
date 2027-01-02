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
"""Unit and TPU parity tests for MiniMax-M3.1 paged MSA attention."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_torchtpu.models.minimax_m3.ops import msa as msa_mod

_FAKE_V7X_TPU_INFO = SimpleNamespace(smem_capacity_bytes=1024 * 1024)


def _exact_block_sparse_reference(
    q: jax.Array,
    main_pool: jax.Array,
    block_tables_0: jax.Array,
    top_blks_128: jax.Array,
    active_blks: jax.Array,
    num_active: jax.Array,
    positions: jax.Array,
    kv_scales: jax.Array,
    num_kv_heads: int,
    scale: float,
) -> jax.Array:
    """Pure-JAX drop-in stand-in for `pallas_prefill_sparse_attn` on CPU."""
    del active_blks, num_active
    num_tokens, num_heads, head_dim = q.shape
    group = num_heads // num_kv_heads
    bs = main_pool.shape[1]
    bq = 128
    top_per_tok = top_blks_128.reshape(num_kv_heads, num_tokens, 128)
    tok_in_blk = jnp.arange(bs, dtype=jnp.int32)

    def _one_token(t_idx: jax.Array) -> jax.Array:
        pos = positions[t_idx]
        qg = q[t_idx].astype(jnp.bfloat16).reshape(num_kv_heads, group, head_dim)

        def _one_head(h_idx: jax.Array) -> jax.Array:
            blks = top_per_tok[h_idx, t_idx]
            valid_blk = blks >= 0
            safe_blks = jnp.where(valid_blk, blks, 0)
            pblks = block_tables_0[safe_blks]
            sel_pos = (safe_blks[:, None] * bs + tok_in_blk[None, :]).reshape(-1)
            keep = jnp.repeat(valid_blk, bs) & (sel_pos <= pos)
            k_h = main_pool[pblks, :, h_idx, 0, :].reshape(-1, head_dim)
            v_h = main_pool[pblks, :, h_idx, 1, :].reshape(-1, head_dim)
            k_h = jnp.where(
                keep[:, None],
                (k_h.astype(jnp.float32) * kv_scales[0]).astype(jnp.bfloat16),
                0,
            )
            v_h = jnp.where(
                keep[:, None],
                (v_h.astype(jnp.float32) * kv_scales[1]).astype(jnp.bfloat16),
                0,
            )
            logits = (
                jnp.einsum(
                    "gd,sd->gs", qg[h_idx], k_h, preferred_element_type=jnp.float32
                )
                * scale
            )
            logits = jnp.where(keep[None, :], logits, -jnp.inf)
            probs = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
            return jnp.einsum(
                "gs,sd->gd", probs, v_h, preferred_element_type=jnp.float32
            )

        return jax.vmap(_one_head)(jnp.arange(num_kv_heads, dtype=jnp.int32)).reshape(
            num_heads, head_dim
        )

    assert num_tokens % bq == 0
    return jax.vmap(_one_token)(jnp.arange(num_tokens, dtype=jnp.int32)).astype(
        jnp.bfloat16
    )


def _make_batch_inputs(
    *,
    num_tokens: int,
    req_specs: list[tuple[int, int]],
    block_size: int = 128,
    num_heads: int = 8,
    num_kv_heads: int = 1,
    head_dim: int = 128,
    max_blocks: int = 24,
    seed: int = 0,
):
    """Build synthetic multi-request paged MSA inputs."""
    rng = np.random.default_rng(seed)
    num_reqs = len(req_specs)
    total_pages = num_reqs * max_blocks + 4

    q = jnp.asarray(
        rng.standard_normal((num_tokens, num_heads, head_dim)) * 0.2
    ).astype(jnp.bfloat16)
    k = jnp.asarray(
        rng.standard_normal((num_tokens, num_kv_heads, head_dim)) * 0.2
    ).astype(jnp.bfloat16)
    v = jnp.asarray(
        rng.standard_normal((num_tokens, num_kv_heads, head_dim)) * 0.2
    ).astype(jnp.bfloat16)
    index_q = jnp.asarray(
        rng.standard_normal((num_tokens, num_kv_heads, head_dim)) * 0.2
    ).astype(jnp.bfloat16)
    index_k = jnp.asarray(rng.standard_normal((num_tokens, head_dim)) * 0.2).astype(
        jnp.bfloat16
    )

    positions = np.zeros(num_tokens, dtype=np.int32)
    qsl = np.zeros(num_reqs + 1, dtype=np.int32)
    seq_lens = np.zeros(num_reqs, dtype=np.int32)
    cursor = 0
    for r, (start_pos, n_tok) in enumerate(req_specs):
        qsl[r] = cursor
        positions[cursor : cursor + n_tok] = np.arange(
            start_pos, start_pos + n_tok, dtype=np.int32
        )
        seq_lens[r] = start_pos + n_tok
        cursor += n_tok
    qsl[num_reqs] = cursor
    assert cursor <= num_tokens

    perm = rng.permutation(total_pages).astype(np.int32)
    block_tables = perm[: num_reqs * max_blocks].reshape(num_reqs, max_blocks)

    main_pool = jnp.asarray(
        rng.standard_normal((total_pages, block_size, num_kv_heads, 2, head_dim)) * 0.2
    ).astype(jnp.bfloat16)
    index_pool = jnp.asarray(
        rng.standard_normal((total_pages, block_size, num_kv_heads, 2, head_dim)) * 0.2
    ).astype(jnp.bfloat16)
    kv_scales = jnp.asarray([1.0, 1.0], dtype=jnp.float32)
    return (
        q,
        k,
        v,
        index_q,
        index_k,
        jnp.asarray(positions),
        jnp.asarray(qsl),
        jnp.asarray(seq_lens),
        jnp.asarray(block_tables),
        main_pool,
        index_pool,
        kv_scales,
    )


def _naive_dense_causal_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Reference exact causal GQA on a single contiguous sequence `[T, H, D]`."""
    t, hq, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    out = np.zeros((t, hq, d), dtype=np.float32)
    k_rep = np.repeat(k.astype(np.float32), group, axis=1)  # [T, Hq, D]
    v_rep = np.repeat(v.astype(np.float32), group, axis=1)
    q_f = q.astype(np.float32)
    for ti in range(t):
        scores = np.einsum("hd,shd->hs", q_f[ti], k_rep[: ti + 1]) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        out[ti] = np.einsum("hs,shd->hd", probs, v_rep[: ti + 1])
    return out


@pytest.mark.parametrize("num_tokens,seq_len", [(16, 12), (256, 200)])
def test_msa_short_sequence_matches_exact_dense_causal(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    seq_len: int,
) -> None:
    """Short sequences (`<= topk_blocks`) must write KV in place and match dense GQA."""
    inputs = _make_batch_inputs(
        num_tokens=num_tokens,
        req_specs=[(0, seq_len)],
        block_size=128,
        num_heads=8,
        num_kv_heads=1,
        head_dim=128,
        max_blocks=16,
        seed=7 + seq_len,
    )
    kwargs = dict(
        num_kv_heads=1,
        block_size=128,
        topk_blocks=16,
        local_blocks=1,
        init_blocks=0,
        scale=128**-0.5,
    )
    pallas_calls = 0

    def _counting_ref(*args, **kw):
        nonlocal pallas_calls
        pallas_calls += 1
        return _exact_block_sparse_reference(*args, **kw)

    if num_tokens >= 128:
        monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
        monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _FAKE_V7X_TPU_INFO)
        monkeypatch.setattr(msa_mod, "pallas_prefill_sparse_attn", _counting_ref)

    new_main, new_idx, out = jax.jit(
        lambda *a: msa_mod._msa_paged_attention_jax(*a, **kwargs)
    )(*inputs)
    if num_tokens >= 128:
        assert pallas_calls > 0

    q, k, v = inputs[0], inputs[1], inputs[2]
    ref = _naive_dense_causal_attention(
        np.asarray(q[:seq_len], dtype=np.float32),
        np.asarray(k[:seq_len], dtype=np.float32),
        np.asarray(v[:seq_len], dtype=np.float32),
        scale=128**-0.5,
    )
    got = np.asarray(out[:seq_len], dtype=np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-3)
    # Padding tokens must be zeroed and both pools must be updated in place.
    np.testing.assert_array_equal(
        np.asarray(out[seq_len:], dtype=np.float32),
        np.zeros((num_tokens - seq_len, 8, 128), dtype=np.float32),
    )
    assert not np.array_equal(np.asarray(new_main), np.asarray(inputs[9]))
    assert not np.array_equal(np.asarray(new_idx), np.asarray(inputs[10]))


@pytest.mark.parametrize(
    "pool_dtype,pack,kv_scales",
    [
        (jnp.bfloat16, 2, [1.0, 1.0]),
        (jnp.float8_e4m3fn, 4, [0.5, 0.25]),
    ],
)
def test_write_kv_pool_bf16_and_fp8_roundtrip(
    pool_dtype: jnp.dtype,
    pack: int,
    kv_scales: list[float],
) -> None:
    """Direct `_write_kv_pool` must match NHD layout for both BF16 and FP8 pools."""
    rng = np.random.default_rng(13)
    num_kv_heads = 2
    groups = (2 * num_kv_heads + pack - 1) // pack
    pool = jnp.zeros((4, 8, groups, pack, 16), dtype=pool_dtype)
    k = jnp.asarray(rng.standard_normal((3, num_kv_heads, 16)) * 0.5).astype(
        jnp.bfloat16
    )
    v = jnp.asarray(rng.standard_normal((3, num_kv_heads, 16)) * 0.5).astype(
        jnp.bfloat16
    )
    slots = jnp.array([2, 11, 25], dtype=jnp.int32)
    valid = jnp.array([True, True, False])
    scales = jnp.asarray(kv_scales, dtype=jnp.float32)

    upd = msa_mod._write_kv_pool(pool, slots, valid, k, v, scales)
    view = msa_mod._PagedPoolNHD(upd, jnp.array([[0, 1, 2, 3]], dtype=jnp.int32), 1)
    for h in range(num_kv_heads):
        k_read = view.read_blocks(
            jnp.array([0, 1, 3], dtype=jnp.int32), jnp.int32(2 * h), 16
        )
        v_read = view.read_blocks(
            jnp.array([0, 1, 3], dtype=jnp.int32), jnp.int32(2 * h + 1), 16
        )
        tol = 1e-3 if pool_dtype == jnp.bfloat16 else 0.15
        np.testing.assert_allclose(
            np.asarray(k_read[0, 2], dtype=np.float32) * kv_scales[0],
            np.asarray(k[0, h], dtype=np.float32),
            rtol=tol,
            atol=tol,
        )
        np.testing.assert_allclose(
            np.asarray(v_read[1, 3], dtype=np.float32) * kv_scales[1],
            np.asarray(v[1, h], dtype=np.float32),
            rtol=tol,
            atol=tol,
        )
        # Invalid token (slot 25 -> page 3, offset 1) must not overwrite pool.
        np.testing.assert_array_equal(
            np.asarray(k_read[2, 1], dtype=np.float32), np.zeros(16, dtype=np.float32)
        )


@pytest.mark.parametrize(
    "case_name,num_tokens,req_specs",
    [
        # 4 concurrent prefill chunks (>= 64 tokens each) -> all stay on Pallas
        ("four_prefill_chunks", 256, [(2200, 64), (2300, 64), (2400, 64), (2500, 64)]),
        # 1 dominant prefill + 7 small requests (7 * 10 = 70 > tail_chunk=32)
        (
            "multi_iteration_tail_loop",
            256,
            [(2200, 180)] + [(2200 + 20 * i, 10) for i in range(7)],
        ),
        # 1 prefill chunk + 7 decode tokens (typical mixed chunked-prefill step)
        (
            "prefill_plus_seven_decodes",
            128,
            [(2200, 120)] + [(2300 + 30 * i, 1) for i in range(7)],
        ),
        # Short prefill (< topk_blocks) mixed with long decode tokens
        (
            "short_prefill_plus_long_decodes",
            128,
            [(0, 100)] + [(2400 + 10 * i, 1) for i in range(4)],
        ),
    ],
)
def test_msa_mixed_chunked_prefill_zero_tail_truncation(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    num_tokens: int,
    req_specs: list[tuple[int, int]],
) -> None:
    """Mixed-batch Pallas dispatch must match pure-JAX fallback with zero truncation."""
    del case_name
    inputs = _make_batch_inputs(
        num_tokens=num_tokens,
        req_specs=req_specs,
        max_blocks=24,
        seed=42,
    )
    kwargs = dict(
        num_kv_heads=1,
        block_size=128,
        topk_blocks=16,
        local_blocks=1,
        init_blocks=0,
        scale=128**-0.5,
    )
    # 1. Exact pure-JAX fallback (default CPU backend -> can_pallas_prefill=False)
    ref_main, ref_idx, ref_out = jax.jit(
        lambda *a: msa_mod._msa_paged_attention_jax(*a, **kwargs)
    )(*inputs)

    # 2. Mixed-batch Pallas dispatch path (mock TPU backend + CPU reference kernel)
    pallas_calls = 0

    def _counting_ref(*args, **kw):
        nonlocal pallas_calls
        pallas_calls += 1
        return _exact_block_sparse_reference(*args, **kw)

    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: _FAKE_V7X_TPU_INFO)
    monkeypatch.setattr(msa_mod, "pallas_prefill_sparse_attn", _counting_ref)
    got_main, got_idx, got_out = jax.jit(
        lambda *a: msa_mod._msa_paged_attention_jax(*a, **kwargs)
    )(*inputs)
    assert pallas_calls > 0

    valid_tokens = sum(n for _, n in req_specs)
    got_valid = np.asarray(got_out[:valid_tokens], dtype=np.float32)
    ref_valid = np.asarray(ref_out[:valid_tokens], dtype=np.float32)

    assert np.all(np.isfinite(got_valid))
    np.testing.assert_allclose(got_valid, ref_valid, rtol=1e-2, atol=1e-3)
    np.testing.assert_array_equal(np.asarray(got_main), np.asarray(ref_main))
    np.testing.assert_array_equal(np.asarray(got_idx), np.asarray(ref_idx))


def test_fp8_index_pool_packs_lossless_bf16_bit_exact() -> None:
    """Verify `--kv-cache-dtype fp8` stores normal finite BF16 (and `±0.0`)
    `index_k` values bit-exact across slots [0, 1] without emitting
    TPU-canonicalized `0xFF` (-NaN) bytes.
    """
    pool = jnp.zeros((4, 16, 1, 2, 16), dtype=jnp.float8_e4m3fn)
    # Cover values > 448, tiny values, and sm==0xFF across both exp<=127 (0xBFFF)
    # and exp>=128 (0xC07F = -3.984375, 0xFEFF).
    vals = jnp.array(
        [
            [
                -2048.0,
                -512.0,
                -1.25e-5,
                -0.0,
                0.0,
                1.25e-5,
                448.0,
                1024.0,
                32768.0,
                -3.984375,
                1.9921875,
                -1.9921875,
                -0.0078125,
                777.0,
                -999.0,
                42.5,
            ],
            [float(i * 100 - 750) for i in range(16)],
        ],
        dtype=jnp.bfloat16,
    )
    slots = jnp.array([0, 17], dtype=jnp.int32)
    valid = jnp.array([True, True])
    upd = msa_mod._write_ik_pool(pool, slots, valid, vals, num_kv_heads=1)
    # Verify no written byte is 0xFF (which TPU canonicalizes to 0x7F in E4M3).
    upd_u8 = np.asarray(jax.lax.bitcast_convert_type(upd, jnp.uint8))
    assert not np.any(upd_u8 == 0xFF)
    tables = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    view = msa_mod._PagedPoolNHD(upd, tables, num_reqs=1)
    recovered = view.read_index_k_blocks(jnp.array([0, 1], dtype=jnp.int32), dim=16)
    got0 = jax.lax.bitcast_convert_type(recovered[0, 0], jnp.uint16)
    exp0 = jax.lax.bitcast_convert_type(vals[0], jnp.uint16)
    got1 = jax.lax.bitcast_convert_type(recovered[1, 1], jnp.uint16)
    exp1 = jax.lax.bitcast_convert_type(vals[1], jnp.uint16)
    np.testing.assert_array_equal(np.asarray(got0), np.asarray(exp0))
    np.testing.assert_array_equal(np.asarray(got1), np.asarray(exp1))

    # Exhaustively verify all 65,536 BF16 bit patterns:
    # - normal finite values (except 0xFF7F) and ±0.0 round-trip bit-exact;
    # - all 254 BF16 subnormals flush cleanly to ±0.0 without colliding with
    #   the (0x00, b1) escape encoding.
    all_bits = np.arange(65536, dtype=np.uint16)
    exp_bits = (all_bits >> 7) & 0xFF
    mant_bits = all_bits & 0x7F
    is_subnormal = (exp_bits == 0) & (mant_bits != 0)
    is_inf_nan = exp_bits == 0xFF
    supported_mask = (~is_subnormal) & (~is_inf_nan) & (all_bits != 0xFF7F)
    assert supported_mask[0xC07F] and supported_mask[0xFEFF]
    test_bits = np.where(~is_inf_nan & (all_bits != 0xFF7F), all_bits, np.uint16(0))
    expected_bits = np.where(
        is_subnormal,
        (all_bits & np.uint16(0x8000)),
        test_bits,
    ).reshape(512, 128)
    test_bf16 = jax.lax.bitcast_convert_type(
        jnp.asarray(test_bits.reshape(512, 128)), jnp.bfloat16
    )
    full_pool = jnp.zeros((32, 16, 1, 2, 128), dtype=jnp.float8_e4m3fn)
    full_upd = msa_mod._write_ik_pool(
        full_pool,
        jnp.arange(512, dtype=jnp.int32),
        jnp.ones((512,), dtype=jnp.bool_),
        test_bf16,
        num_kv_heads=1,
    )
    full_u8 = np.asarray(jax.lax.bitcast_convert_type(full_upd, jnp.uint8))
    assert not np.any(full_u8 == 0xFF)
    full_view = msa_mod._PagedPoolNHD(
        full_upd, jnp.arange(32, dtype=jnp.int32)[None, :], num_reqs=1
    )
    full_rec = full_view.read_index_k_blocks(
        jnp.arange(32, dtype=jnp.int32), dim=128
    ).reshape(512, 128)
    full_got = np.asarray(jax.lax.bitcast_convert_type(full_rec, jnp.uint16))
    np.testing.assert_array_equal(full_got, expected_bits)
    # Explicitly confirm subnormals 0x007F and 0x807E flush to +0.0 / -0.0.
    flat_got = full_got.reshape(-1)
    assert flat_got[0x007F] == 0x0000
    assert flat_got[0x807E] == 0x8000


def test_sparse_decode_ignores_nan_inf_unwritten_future_slots() -> None:
    """Unwritten future KV slots filled with NaN/Inf must never poison output."""
    inputs = _make_batch_inputs(
        num_tokens=1,
        req_specs=[(40, 1)],  # pos 40 -> tail page has unwritten slots 41..47
        block_size=8,
        head_dim=16,
        max_blocks=8,
        seed=99,
    )
    kwargs = dict(
        num_kv_heads=1,
        block_size=8,
        topk_blocks=3,
        local_blocks=1,
        init_blocks=0,
        scale=16**-0.5,
    )
    _, _, ref_out = msa_mod._msa_paged_attention_jax(*inputs, **kwargs)
    # Poison unwritten tail slots (pos 41..47) in the physical page of block 5.
    block_tables = np.asarray(inputs[8]).reshape(-1)
    tail_phys_page = int(block_tables[5])
    dirty_main = np.asarray(inputs[9], dtype=np.float32)
    dirty_main[tail_phys_page, 1:4, ...] = np.nan
    dirty_main[tail_phys_page, 4:8, ...] = np.inf
    dirty_inputs = list(inputs)
    dirty_inputs[9] = jnp.asarray(dirty_main, dtype=jnp.bfloat16)
    _, _, got_out = msa_mod._msa_paged_attention_jax(*dirty_inputs, **kwargs)
    assert np.all(np.isfinite(np.asarray(got_out, dtype=np.float32)))
    np.testing.assert_allclose(
        np.asarray(got_out, dtype=np.float32),
        np.asarray(ref_out, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )


def test_msa_rejects_hnd_kv_pool_layout() -> None:
    """Reject 5-D HND KV cache pools `[pages, 2*Hkv, D/pack, pack, page_size]`."""
    inputs = list(
        _make_batch_inputs(
            num_tokens=4,
            req_specs=[(0, 4)],
            block_size=128,
            num_heads=8,
            num_kv_heads=1,
            head_dim=128,
            max_blocks=2,
            seed=11,
        )
    )
    # Replace main_pool with an HND-shaped 5-D pool (shape[1] == 2*Hkv != 128).
    inputs[9] = jnp.zeros((6, 2, 64, 2, 128), dtype=jnp.bfloat16)
    with pytest.raises(NotImplementedError, match="NHD"):
        msa_mod._msa_paged_attention_jax(
            *inputs,
            num_kv_heads=1,
            block_size=128,
            topk_blocks=2,
            local_blocks=1,
            init_blocks=0,
            scale=128**-0.5,
        )


def test_msa_prefill_stage1_512_subtiles_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise BQ_S1=512 (sub_per_s1=4) across 2 Stage-1 tiles at num_tokens=1024."""
    req_specs = [(128, 700), (640, 1)]
    inputs = _make_batch_inputs(
        num_tokens=1024,
        req_specs=req_specs,
        block_size=128,
        num_heads=8,
        num_kv_heads=1,
        head_dim=128,
        max_blocks=10,
        seed=31,
    )
    kwargs = dict(
        num_kv_heads=1,
        block_size=128,
        topk_blocks=3,
        local_blocks=1,
        init_blocks=0,
        scale=128**-0.5,
    )
    ref_main, ref_idx, ref_out = msa_mod._msa_paged_attention_jax(*inputs, **kwargs)
    pallas_calls = 0

    def _counting_ref(*args, **kw):
        nonlocal pallas_calls
        pallas_calls += 1
        return _exact_block_sparse_reference(*args, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(jax, "default_backend", lambda: "tpu")
        mp.setattr(pltpu, "get_tpu_info", lambda: _FAKE_V7X_TPU_INFO)
        mp.setattr(msa_mod, "pallas_prefill_sparse_attn", _counting_ref)
        got_main, got_idx, got_out = msa_mod._msa_paged_attention_jax(*inputs, **kwargs)
    assert pallas_calls > 0

    valid_tokens = sum(n for _, n in req_specs)
    np.testing.assert_allclose(
        np.asarray(got_out[:valid_tokens], dtype=np.float32),
        np.asarray(ref_out[:valid_tokens], dtype=np.float32),
        rtol=1e-2,
        atol=1e-3,
    )
    np.testing.assert_array_equal(np.asarray(got_main), np.asarray(ref_main))
    np.testing.assert_array_equal(np.asarray(got_idx), np.asarray(ref_idx))


def test_pallas_prefill_smem_guard_falls_back_when_exceeding_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pallas prefill admission checks scalar-prefetch SMEM capacity with headroom."""
    v7x_budget = 1024 * 1024 - msa_mod._PALLAS_SMEM_HEADROOM_BYTES
    # Served config (Hkv=1, T=4096, 256K -> max_blocks=2048) fits with wide margin.
    assert msa_mod._pallas_prefill_smem_bytes(1, 4096, 2048) <= v7x_budget
    # Extreme configs (1M context or Hkv=4 at 256K) exceed 1 MiB SMEM budget.
    assert msa_mod._pallas_prefill_smem_bytes(1, 4096, 8192) > v7x_budget
    assert msa_mod._pallas_prefill_smem_bytes(4, 4096, 2048) > v7x_budget

    inputs = _make_batch_inputs(
        num_tokens=128,
        req_specs=[(0, 96)],
        block_size=128,
        num_heads=4,
        num_kv_heads=1,
        head_dim=128,
        max_blocks=4,
        seed=53,
    )
    kwargs = dict(
        num_kv_heads=1,
        block_size=128,
        topk_blocks=4,
        local_blocks=1,
        init_blocks=0,
        scale=128**-0.5,
    )
    ref_main, ref_idx, ref_out = msa_mod._msa_paged_attention_jax(*inputs, **kwargs)

    def _fail_if_pallas(*args, **kw):
        raise AssertionError("Pallas prefill must fall back when SMEM budget overflows")

    warnings_logged: list[tuple[object, ...]] = []

    with monkeypatch.context() as mp:
        mp.setattr(jax, "default_backend", lambda: "tpu")
        mp.setattr(
            pltpu,
            "get_tpu_info",
            lambda: SimpleNamespace(
                smem_capacity_bytes=msa_mod._PALLAS_SMEM_HEADROOM_BYTES
            ),
        )
        mp.setattr(msa_mod, "pallas_prefill_sparse_attn", _fail_if_pallas)
        mp.setattr(
            msa_mod.logger,
            "warning_once",
            lambda *args: warnings_logged.append(args),
        )
        got_main, got_idx, got_out = msa_mod._msa_paged_attention_jax(*inputs, **kwargs)

    assert len(warnings_logged) == 1
    formatted = str(warnings_logged[0][0]) % warnings_logged[0][1:]
    expected_smem = msa_mod._pallas_prefill_smem_bytes(1, 128, 4)
    assert "SMEM" in formatted
    assert str(expected_smem) in formatted
    assert warnings_logged[0][1:] == (expected_smem, 0, 1, 128, 4)
    np.testing.assert_array_equal(np.asarray(got_out), np.asarray(ref_out))
    np.testing.assert_array_equal(np.asarray(got_main), np.asarray(ref_main))
    np.testing.assert_array_equal(np.asarray(got_idx), np.asarray(ref_idx))


def test_msa_init_blocks_retained_decode_and_prefill_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """init_blocks > 0 retains leading blocks on both decode and Pallas prefill."""
    block_size = 128
    num_heads = 4
    num_kv_heads = 1
    head_dim = 128
    max_blocks = 4
    scale = head_dim**-0.5
    # Permuted physical pages for logical blocks [0, 1, 2, 3].
    block_tables = jnp.array([[2, 0, 3, 1]], dtype=jnp.int32)

    main_np = np.zeros((max_blocks, block_size, num_kv_heads, 2, head_dim), np.float32)
    idx_np = np.zeros((max_blocks, block_size, num_kv_heads, 2, head_dim), np.float32)
    # Logical block 0 (phys 2): lowest index score (-10) but strong positive K/V.
    idx_np[2, :, 0, 0, 0] = -10.0
    main_np[2, :, 0, 0, 0] = 4.0
    main_np[2, :, 0, 1, 0] = 5.0
    # Logical blocks 1 & 2 (phys 0, 3): high index scores (+10, +8), negative V.
    idx_np[0, :, 0, 0, 0] = 10.0
    main_np[0, :, 0, 0, 0] = 4.0
    main_np[0, :, 0, 1, 0] = -3.0
    idx_np[3, :, 0, 0, 0] = 8.0
    main_np[3, :, 0, 0, 0] = 4.0
    main_np[3, :, 0, 1, 0] = -3.0

    main_pool = jnp.asarray(main_np, dtype=jnp.bfloat16)
    index_pool = jnp.asarray(idx_np, dtype=jnp.bfloat16)
    kv_scales = jnp.array([1.0, 1.0], dtype=jnp.float32)

    # 1. Decode path (num_tokens=1, pos=384 in logical block 3).
    q_dec = jnp.zeros((1, num_heads, head_dim), dtype=jnp.bfloat16).at[:, :, 0].set(1.0)
    k_dec = jnp.zeros((1, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    v_dec = jnp.zeros((1, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    iq_dec = (
        jnp.zeros((1, num_kv_heads, head_dim), dtype=jnp.bfloat16).at[:, :, 0].set(1.0)
    )
    ik_dec = jnp.zeros((1, head_dim), dtype=jnp.bfloat16)
    pos_dec = jnp.array([3 * block_size], dtype=jnp.int32)
    qsl_dec = jnp.array([0, 1], dtype=jnp.int32)
    sl_dec = jnp.array([3 * block_size + 1], dtype=jnp.int32)
    dec_inputs = (
        q_dec,
        k_dec,
        v_dec,
        iq_dec,
        ik_dec,
        pos_dec,
        qsl_dec,
        sl_dec,
        block_tables,
        main_pool,
        index_pool,
        kv_scales,
    )
    common_kw = dict(
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        topk_blocks=2,
        local_blocks=1,
        scale=scale,
    )
    _, _, dec_init1 = msa_mod._msa_paged_attention_jax(
        *dec_inputs, init_blocks=1, **common_kw
    )
    _, _, dec_init0 = msa_mod._msa_paged_attention_jax(
        *dec_inputs, init_blocks=0, **common_kw
    )
    # Exact expectation over {block 0, block 3[0]}: 128 keys with logit 4*scale
    # and v=5, plus 1 local key with logit 0 and v=0.
    w_init = 128.0 * np.exp(4.0 * scale)
    expected_dec0 = 5.0 * w_init / (w_init + 1.0)
    np.testing.assert_allclose(
        np.asarray(dec_init1[0, :, 0], dtype=np.float32),
        np.full((num_heads,), expected_dec0, dtype=np.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    assert float(np.min(np.asarray(dec_init1[0, :, 0], dtype=np.float32))) > 4.0
    assert float(np.max(np.asarray(dec_init0[0, :, 0], dtype=np.float32))) < -2.0

    # 2. Mocked TPU Pallas prefill path (num_tokens=128, pos=384..511 in block 3).
    q_pre = (
        jnp.zeros((128, num_heads, head_dim), dtype=jnp.bfloat16).at[:, :, 0].set(1.0)
    )
    k_pre = jnp.zeros((128, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    v_pre = jnp.zeros((128, num_kv_heads, head_dim), dtype=jnp.bfloat16)
    iq_pre = (
        jnp.zeros((128, num_kv_heads, head_dim), dtype=jnp.bfloat16)
        .at[:, :, 0]
        .set(1.0)
    )
    ik_pre = jnp.zeros((128, head_dim), dtype=jnp.bfloat16)
    pos_pre = jnp.arange(3 * block_size, 4 * block_size, dtype=jnp.int32)
    qsl_pre = jnp.array([0, 128], dtype=jnp.int32)
    sl_pre = jnp.array([4 * block_size], dtype=jnp.int32)
    pre_inputs = (
        q_pre,
        k_pre,
        v_pre,
        iq_pre,
        ik_pre,
        pos_pre,
        qsl_pre,
        sl_pre,
        block_tables,
        main_pool,
        index_pool,
        kv_scales,
    )
    _, _, ref_pre_init1 = msa_mod._msa_paged_attention_jax(
        *pre_inputs, init_blocks=1, **common_kw
    )

    recorded_top: list[np.ndarray] = []

    def _recording_ref(q_a, mp_a, bt0_a, top_a, *rest, **kw):
        jax.debug.callback(lambda x: recorded_top.append(np.asarray(x)), top_a)
        return _exact_block_sparse_reference(q_a, mp_a, bt0_a, top_a, *rest, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(jax, "default_backend", lambda: "tpu")
        mp.setattr(pltpu, "get_tpu_info", lambda: _FAKE_V7X_TPU_INFO)
        mp.setattr(msa_mod, "pallas_prefill_sparse_attn", _recording_ref)
        _, _, got_pre_init1 = msa_mod._msa_paged_attention_jax(
            *pre_inputs, init_blocks=1, **common_kw
        )
        _, _, got_pre_init0 = msa_mod._msa_paged_attention_jax(
            *pre_inputs, init_blocks=0, **common_kw
        )
    jax.effects_barrier()

    assert len(recorded_top) == 2
    # init_blocks=1 selects {0, 3} for every query token; init_blocks=0 drops 0.
    top_init1 = recorded_top[0][0, 0, :, :2]
    top_init0 = recorded_top[1][0, 0, :, :2]
    assert np.all(np.any(top_init1 == 0, axis=-1))
    assert np.all(np.any(top_init1 == 3, axis=-1))
    assert not np.any(top_init0 == 0)
    np.testing.assert_allclose(
        np.asarray(got_pre_init1, dtype=np.float32),
        np.asarray(ref_pre_init1, dtype=np.float32),
        rtol=1e-2,
        atol=1e-3,
    )
    assert float(np.min(np.asarray(got_pre_init1[:, :, 0], dtype=np.float32))) > 2.5
    assert float(np.max(np.asarray(got_pre_init0[:, :, 0], dtype=np.float32))) < -1.5


def test_msa_end_to_end_fp8_kv_non_unit_scales_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end FP8 E4M3 KV flow with non-unit kv_scales falls back off Pallas."""
    # Req 1 has 4 cached prefix blocks + 1 decode token (5 blocks > topk_blocks=2),
    # exercising real sparse top-k eviction on escape-packed FP8 index_k.
    req_specs = [(0, 110), (512, 1)]
    inputs = list(
        _make_batch_inputs(
            num_tokens=128,
            req_specs=req_specs,
            block_size=128,
            num_heads=8,
            num_kv_heads=1,
            head_dim=128,
            max_blocks=6,
            seed=41,
        )
    )
    kwargs = dict(
        num_kv_heads=1,
        block_size=128,
        topk_blocks=2,
        local_blocks=1,
        init_blocks=0,
        scale=128**-0.5,
    )

    # 1. BF16 reference with unit scales.
    _, ref_idx, ref_out = msa_mod._msa_paged_attention_jax(*inputs, **kwargs)

    # 2. FP8 E4M3 KV pools + non-unit kv_scales (0.25, 0.5) under mocked TPU backend.
    fp8_inputs = list(inputs)
    kv_scales = jnp.array([0.25, 0.5], dtype=jnp.float32)
    bf16_main = inputs[9].astype(jnp.float32)
    fp8_main = jnp.stack(
        [
            jnp.clip(bf16_main[:, :, :, 0, :] / kv_scales[0], -448.0, 448.0).astype(
                jnp.float8_e4m3fn
            ),
            jnp.clip(bf16_main[:, :, :, 1, :] / kv_scales[1], -448.0, 448.0).astype(
                jnp.float8_e4m3fn
            ),
        ],
        axis=3,
    )
    fp8_idx = jnp.zeros(inputs[10].shape, dtype=jnp.float8_e4m3fn)
    block_tables_np = np.asarray(inputs[8])
    for blk in range(4):
        page_id = int(block_tables_np[1, blk])
        pre_slots = jnp.arange(page_id * 128, (page_id + 1) * 128, dtype=jnp.int32)
        pre_ik = inputs[10][page_id, :, 0, 0, :]
        fp8_idx = msa_mod._write_ik_pool(
            fp8_idx,
            pre_slots,
            jnp.ones((128,), dtype=jnp.bool_),
            pre_ik,
            num_kv_heads=1,
        )
    fp8_inputs[9] = fp8_main
    fp8_inputs[10] = fp8_idx
    fp8_inputs[11] = kv_scales

    pallas_calls = 0

    def _fail_if_pallas(*args, **kw):
        nonlocal pallas_calls
        pallas_calls += 1
        raise AssertionError("FP8 KV must fall back to JAX scan, not Pallas prefill")

    with monkeypatch.context() as mp:
        mp.setattr(jax, "default_backend", lambda: "tpu")
        mp.setattr(msa_mod, "pallas_prefill_sparse_attn", _fail_if_pallas)
        out_main, out_idx, fp8_out = msa_mod._msa_paged_attention_jax(
            *fp8_inputs, **kwargs
        )

    assert pallas_calls == 0
    assert out_main.dtype == jnp.float8_e4m3fn
    assert out_idx.dtype == jnp.float8_e4m3fn
    req0_page0 = int(np.asarray(inputs[8])[0, 0])
    decoded_req0_ik = msa_mod._PagedPoolNHD(
        out_idx, inputs[8], len(req_specs)
    ).read_index_k_blocks(jnp.array([req0_page0], dtype=jnp.int32), 128)[0, :110, :]
    np.testing.assert_array_equal(
        np.asarray(decoded_req0_ik, dtype=np.float32),
        np.asarray(ref_idx[req0_page0, :110, 0, 0, :], dtype=np.float32),
    )

    valid_tokens = sum(n for _, n in req_specs)
    got_v = np.asarray(fp8_out[:valid_tokens], dtype=np.float32)
    ref_v = np.asarray(ref_out[:valid_tokens], dtype=np.float32)
    assert np.all(np.isfinite(got_v))
    cos = float(
        np.dot(got_v.ravel(), ref_v.ravel())
        / (np.linalg.norm(got_v.ravel()) * np.linalg.norm(ref_v.ravel()) + 1e-12)
    )
    assert cos > 0.995, f"FP8 KV end-to-end cosine too low: {cos}"
    np.testing.assert_allclose(got_v, ref_v, rtol=1e-1, atol=1.5e-2)


@pytest.mark.parametrize("pool_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_msa_paged_attention_fake_tensor_mode(pool_dtype: torch.dtype) -> None:
    """_msa_paged_op.register_fake returns exact shapes and dtypes for all 3 outputs."""
    with FakeTensorMode():
        q = torch.empty((4, 8, 128), dtype=torch.bfloat16)
        k = torch.empty((4, 1, 128), dtype=torch.bfloat16)
        v = torch.empty((4, 1, 128), dtype=torch.bfloat16)
        index_q = torch.empty((4, 1, 128), dtype=torch.bfloat16)
        index_k = torch.empty((4, 128), dtype=torch.bfloat16)
        positions = torch.empty((4,), dtype=torch.int64)
        query_start_loc = torch.empty((2,), dtype=torch.int64)
        seq_lens = torch.empty((1,), dtype=torch.int64)
        block_tables = torch.empty((1, 2), dtype=torch.int64)
        main_pool = torch.empty((2, 128, 1, 2, 128), dtype=pool_dtype)
        index_pool = torch.empty((2, 128, 1, 2, 128), dtype=pool_dtype)
        kv_scales = torch.empty((2,), dtype=torch.bfloat16)

        new_main, new_idx, raw_out = msa_mod._msa_paged_op(
            q,
            k,
            v,
            index_q,
            index_k,
            positions,
            query_start_loc,
            seq_lens,
            block_tables,
            main_pool,
            index_pool,
            kv_scales,
            1,
            128,
            16,
            1,
            0,
            128**-0.5,
        )
        out = msa_mod.msa_paged_attention(
            q=q,
            k=k,
            v=v,
            index_q=index_q,
            index_k=index_k,
            positions=positions,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_tables=block_tables,
            main_pool=main_pool,
            index_pool=index_pool,
            kv_scales=kv_scales,
            num_kv_heads=1,
        )

    assert new_main.shape == main_pool.shape
    assert new_main.dtype == pool_dtype
    assert new_idx.shape == index_pool.shape
    assert new_idx.dtype == pool_dtype
    assert raw_out.shape == q.shape
    assert raw_out.dtype == q.dtype
    assert out.shape == q.shape
    assert out.dtype == q.dtype


def test_msa_paged_attention_forwards_args_and_updates_pools_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """msa_paged_attention forwards all 18 args in order and mutates pools in place."""
    head_dim = 128
    q = torch.randn((4, 8, head_dim), dtype=torch.bfloat16)
    k = torch.randn((4, 1, head_dim), dtype=torch.bfloat16)
    v = torch.randn((4, 1, head_dim), dtype=torch.bfloat16)
    index_q = torch.randn((4, 1, head_dim), dtype=torch.bfloat16)
    index_k = torch.randn((4, head_dim), dtype=torch.bfloat16)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    query_start_loc = torch.tensor([0, 4], dtype=torch.int64)
    seq_lens = torch.tensor([4], dtype=torch.int64)
    block_tables = torch.tensor([[0, 1]], dtype=torch.int64)
    main_pool = torch.zeros((2, 128, 1, 2, head_dim), dtype=torch.bfloat16)
    index_pool = torch.zeros((2, 128, 1, 2, head_dim), dtype=torch.bfloat16)
    kv_scales = torch.tensor([0.25, 0.5], dtype=torch.bfloat16)

    updated_main = torch.full_like(main_pool, 1.5)
    updated_index = torch.full_like(index_pool, -2.0)
    sentinel_out = torch.full_like(q, 0.75)
    recorded_args: list[tuple[object, ...]] = []

    def _spy_op(*args) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recorded_args.append(args)
        return updated_main, updated_index, sentinel_out

    monkeypatch.setattr(msa_mod, "_msa_paged_op", _spy_op)

    out = msa_mod.msa_paged_attention(
        q=q,
        k=k,
        v=v,
        index_q=index_q,
        index_k=index_k,
        positions=positions,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_tables=block_tables,
        main_pool=main_pool,
        index_pool=index_pool,
        kv_scales=kv_scales,
        num_kv_heads=1,
        block_size=128,
        topk_blocks=16,
        local_blocks=1,
        init_blocks=2,
        scale=None,
    )

    assert out is sentinel_out
    assert torch.equal(main_pool, updated_main)
    assert torch.equal(index_pool, updated_index)
    assert len(recorded_args) == 1
    args = recorded_args[0]
    assert len(args) == 18
    assert args[0] is q
    assert args[1] is k
    assert args[2] is v
    assert args[3] is index_q
    assert args[4] is index_k
    for idx, src in (
        (5, positions),
        (6, query_start_loc),
        (7, seq_lens),
        (8, block_tables),
    ):
        assert isinstance(args[idx], torch.Tensor)
        assert args[idx].dtype == torch.int32
        assert torch.equal(args[idx], src.to(torch.int32))
    assert args[9] is main_pool
    assert args[10] is index_pool
    assert isinstance(args[11], torch.Tensor)
    assert args[11].dtype == torch.float32
    assert torch.equal(args[11], kv_scales.to(torch.float32))
    assert args[12:] == (1, 128, 16, 1, 2, head_dim**-0.5)

    with pytest.raises(AssertionError, match="main_pool must be floating-point"):
        msa_mod.msa_paged_attention(
            q=q,
            k=k,
            v=v,
            index_q=index_q,
            index_k=index_k,
            positions=positions,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_tables=block_tables,
            main_pool=torch.zeros((2, 128, 1, 2, head_dim), dtype=torch.int32),
            index_pool=index_pool,
            kv_scales=kv_scales,
            num_kv_heads=1,
        )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("num_tokens", "num_kv_heads", "req_specs"),
    [
        pytest.param(256, 1, [(640, 192), (768, 1)], id="t256_hkv1"),
        pytest.param(256, 1, [(640, 120), (768, 1)], id="t256_empty_qtile_hkv1"),
        pytest.param(512, 1, [(640, 448), (768, 1)], id="t512_s1_subtiles_hkv1"),
        pytest.param(256, 2, [(640, 192), (768, 1)], id="t256_hkv2"),
        pytest.param(256, 4, [(640, 192), (768, 1)], id="t256_hkv4"),
    ],
)
def test_msa_prefill_pallas_matches_jax_ref_on_tpu(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    num_kv_heads: int,
    req_specs: list[tuple[int, int]],
) -> None:
    """Compile and run real TPU Pallas sparse prefill kernel vs independent JAX path.

    Covers genuine top-k sparse block eviction (keeping 2 including the local block
    and evicting up to 7), BQ_S1=512 (sub_per_s1=4) Stage-1 regrouping into Stage-2
    Pallas DMA, and all Hkv unpack paths (Hkv=1, 2, 4) with NaN/Inf-poisoned
    unwritten KV slots on mixed prefill+decode batches.
    """
    if jax.default_backend() != "tpu":
        pytest.skip("requires physical TPU backend")

    inputs = _make_batch_inputs(
        num_tokens=num_tokens,
        req_specs=req_specs,
        block_size=128,
        num_heads=8,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        max_blocks=10,
        seed=23 + num_kv_heads + (num_tokens // 256),
    )
    # Poison unwritten tail slots of req 0's final block and req 1's 7th block.
    block_tables = np.asarray(inputs[8])
    dirty_main = np.asarray(inputs[9], dtype=np.float32)
    req0_end = req_specs[0][0] + req_specs[0][1]
    req0_last_blk = (req0_end - 1) // 128
    req0_tail_start = req0_end - req0_last_blk * 128
    if req0_tail_start < 128:
        mid = req0_tail_start + (128 - req0_tail_start) // 2
        dirty_main[int(block_tables[0, req0_last_blk]), req0_tail_start:mid, ...] = (
            np.nan
        )
        dirty_main[int(block_tables[0, req0_last_blk]), mid:128, ...] = np.inf
    dirty_main[int(block_tables[1, 6]), 1:64, ...] = np.nan
    dirty_inputs = list(inputs)
    dirty_inputs[9] = jnp.asarray(dirty_main, dtype=jnp.bfloat16)

    kwargs = dict(
        num_kv_heads=num_kv_heads,
        block_size=128,
        topk_blocks=2,
        local_blocks=1,
        init_blocks=0,
        scale=128**-0.5,
    )

    # 1. Real TPU Pallas path (Stage-1 tiled indexer + compiled Pallas Stage-2).
    pallas_calls = 0
    orig_pallas = msa_mod.pallas_prefill_sparse_attn

    def _spy_pallas(*args, **kw):
        nonlocal pallas_calls
        pallas_calls += 1
        return orig_pallas(*args, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(msa_mod, "pallas_prefill_sparse_attn", _spy_pallas)
        got_main, got_idx, got_out = jax.jit(
            lambda *args: msa_mod._msa_paged_attention_jax(*args, **kwargs)
        )(*dirty_inputs)
        jax.block_until_ready(got_out)
    assert pallas_calls > 0, "Expected TPU test to trace pallas_prefill_sparse_attn"

    # 2. Independent end-to-end pure-JAX path (per-token indexer + attention).
    with monkeypatch.context() as mp:
        mp.setattr(jax, "default_backend", lambda: "cpu")
        ref_main, ref_idx, ref_out = jax.jit(
            lambda *args: msa_mod._msa_paged_attention_jax(*args, **kwargs)
        )(*dirty_inputs)
        jax.block_until_ready(ref_out)

    valid_tokens = sum(n for _, n in req_specs)
    got_v = np.asarray(got_out[:valid_tokens], dtype=np.float32)
    ref_v = np.asarray(ref_out[:valid_tokens], dtype=np.float32)

    assert np.all(np.isfinite(got_v))
    cos = float(
        np.dot(got_v.ravel(), ref_v.ravel())
        / (np.linalg.norm(got_v.ravel()) * np.linalg.norm(ref_v.ravel()) + 1e-12)
    )
    assert cos > 0.999, f"Pallas vs JAX ref cosine too low: {cos}"
    np.testing.assert_allclose(got_v, ref_v, rtol=2e-2, atol=2e-2)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_main, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_main, jnp.uint16)),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_idx, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_idx, jnp.uint16)),
    )
