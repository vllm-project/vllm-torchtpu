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
"""CPU unit tests for MiniMax-M3.1 paged MSA attention dispatch and numerics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.ops import msa as msa_mod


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
    """Pure-JAX drop-in stand-in for `_pallas_prefill_sparse_attn_v2` on CPU."""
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
            blks = top_per_tok[h_idx, t_idx, :16]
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
    if num_tokens >= 128:
        monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
        monkeypatch.setattr(
            msa_mod, "_pallas_prefill_sparse_attn_v2", _exact_block_sparse_reference
        )

    new_main, new_idx, out = jax.jit(
        lambda *a: msa_mod._msa_paged_attention_jax(*a, **kwargs)
    )(*inputs)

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
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(
        msa_mod, "_pallas_prefill_sparse_attn_v2", _exact_block_sparse_reference
    )
    got_main, got_idx, got_out = jax.jit(
        lambda *a: msa_mod._msa_paged_attention_jax(*a, **kwargs)
    )(*inputs)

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
    # Include values > 448, tiny values, and 0x3FFF / 0xBFFF (low byte 0xFF).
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
                -65504.0,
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
