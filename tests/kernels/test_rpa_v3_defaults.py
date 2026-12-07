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
"""CPU unit tests for RPAv3 TPU v7x default block sizes and validation."""

from unittest import mock

import jax.numpy as jnp
import pytest

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as rpa_v3


def test_shared_prefix_decode_env_default_and_block_sizes():
    assert envs.VLLM_TPU_ENABLE_SHARED_PREFIX_DECODE is False
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):
        for kv_dtype, page_size in [
            (jnp.bfloat16, 800),
            (jnp.bfloat16, 1024),
            (jnp.float8_e4m3fn, 1600),
            (jnp.float8_e4m3fn, 1792),
        ]:
            d = rpa_v3.get_default_block_sizes(
                jnp.bfloat16,
                kv_dtype,
                12,
                2,
                256,
                page_size,
                16,
                16,
                100,
                case=rpa_v3.RpaCase.DECODE,
                share_decode_prefix=True,
            )
            assert d["bq_sz"] == 1
            assert d["bq_csz"] == 1
            assert d["bkv_sz"] % page_size == 0
            assert d["bkv_sz"] % d["bkv_csz"] == 0
            assert (d["bkv_csz"] % page_size == 0) or (
                d["bkv_csz"] % min(page_size, 128) == 0
            )


@pytest.mark.parametrize(
    ("kv_dtype", "page_size", "expected_bkv_sz"),
    [
        (jnp.float8_e4m3fn, 1600, 6400),
        (jnp.float8_e4m3fn, 1664, 6656),
        (jnp.float8_e4m3fn, 1792, 7168),
        (jnp.bfloat16, 800, 3200),
        (jnp.bfloat16, 832, 3328),
        (jnp.bfloat16, 1024, 4096),
    ],
)
def test_small_static_verify_reuses_decode_tiling(kv_dtype, page_size, expected_bkv_sz):
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):
        pps = (262144 + page_size - 1) // page_size
        sv = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            12,
            2,
            256,
            page_size,
            256,
            64,
            pps,
            case=rpa_v3.RpaCase.PREFILL,
            static_q_len=4,
        )
        assert sv == {
            "bq_sz": 4,
            "bkv_sz": expected_bkv_sz,
            "bq_csz": 4,
            "bkv_csz": page_size,
        }
        # Large chunked prefill (>8) keeps prefill tiling unchanged.
        big = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            12,
            2,
            256,
            page_size,
            4096,
            64,
            pps,
            case=rpa_v3.RpaCase.PREFILL,
            static_q_len=64,
        )
        assert big["bq_sz"] >= 192


@pytest.mark.parametrize(
    ("kv_dtype", "page_size", "expected_decode", "expected_mixed"),
    [
        (jnp.bfloat16, 800, (1, 3200, 1, 800), (192, 6400, 64, 1280)),
        (jnp.bfloat16, 832, (1, 3328, 1, 832), (256, 6656, 64, 512)),
        (jnp.bfloat16, 1024, (1, 4096, 1, 1024), (512, 2048, 128, 1024)),
        (jnp.float8_e4m3fn, 1600, (1, 6400, 1, 1600), (256, 6400, 128, 1280)),
        (jnp.float8_e4m3fn, 1664, (1, 6656, 1, 1664), (256, 6656, 128, 512)),
        (jnp.float8_e4m3fn, 1792, (1, 7168, 1, 1792), (256, 3584, 128, 512)),
    ],
)
def test_v7x_default_block_sizes_valid(
    kv_dtype, page_size, expected_decode, expected_mixed
):
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):
        d = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            12,
            2,
            256,
            page_size,
            8,
            32,
            100,
            case=rpa_v3.RpaCase.DECODE,
        )
        m = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            kv_dtype,
            12,
            2,
            256,
            page_size,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
        )
    d_tup = (d["bq_sz"], d["bkv_sz"], d["bq_csz"], d["bkv_csz"])
    m_tup = (m["bq_sz"], m["bkv_sz"], m["bq_csz"], m["bkv_csz"])
    assert d_tup == expected_decode
    assert m_tup == expected_mixed
    assert d_tup[1] % page_size == 0 and d_tup[1] % d_tup[3] == 0
    assert m_tup[1] % page_size == 0 and m_tup[1] % m_tup[3] == 0
    assert (m_tup[3] % page_size == 0) or (m_tup[3] % min(page_size, 128) == 0)


def _fp32_rpa_ref(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, sm_scale):
    """Unquantized FP32 softmax reference over real sequences."""
    import numpy as np

    merged_kv = rpa_v3.merge_kv(k, v)
    _, page_size, nkv_x2_pack, kv_packing, head_dim = kv_cache.shape
    num_kv_heads_x2 = nkv_x2_pack * kv_packing
    actual_num_q_heads, actual_num_kv_heads = q.shape[1], k.shape[1]
    rep = actual_num_q_heads // actual_num_kv_heads
    pages_per_seq = page_indices.shape[0] // kv_lens.shape[0]
    outs = []
    for i in range(int(dist[-1])):
        qs, qe = int(cu_q_lens[i]), int(cu_q_lens[i + 1])
        ql, kvl = qe - qs, int(kv_lens[i])
        num_p = (kvl + page_size - 1) // page_size
        idx = page_indices[i * pages_per_seq : i * pages_per_seq + num_p]
        gathered = kv_cache[idx].reshape(-1, *kv_cache.shape[-3:])
        gathered = gathered.at[kvl - ql : kvl].set(merged_kv[qs:qe])
        kv = gathered.reshape(-1, num_kv_heads_x2, head_dim)[
            :, : actual_num_kv_heads * 2, :
        ].reshape(-1, actual_num_kv_heads, head_dim * 2)
        ki = jnp.repeat(kv[:kvl, :, :head_dim].astype(jnp.float32), rep, axis=1)
        vi = jnp.repeat(kv[:kvl, :, head_dim:].astype(jnp.float32), rep, axis=1)
        qi = q[qs:qe].astype(jnp.float32)
        attn = jnp.einsum("qhd,khd->hqk", qi, ki) * sm_scale
        mask = ((kvl - ql) + jnp.arange(ql)[:, None] >= jnp.arange(kvl)[None, :])[None]
        probs = jnp.exp(
            jnp.where(mask, attn, -1e30)
            - jnp.max(jnp.where(mask, attn, -1e30), axis=-1, keepdims=True)
        )
        probs = probs / jnp.sum(probs, axis=-1, keepdims=True)
        outs.append(jnp.einsum("hqk,khd->qhd", probs, vi))
    return np.asarray(jnp.concatenate(outs, axis=0))


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype_name", ["bf16", "fp8"])
def test_high_logit_variance_parity(kv_dtype_name: str):
    """High logit std (>= 3) with q_scale=None must not break FP8/BF16 parity."""
    import jax
    import numpy as np

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    kv_dtype = jnp.bfloat16 if kv_dtype_name == "bf16" else jnp.float8_e4m3fn
    page_size = 256 if kv_dtype == jnp.bfloat16 else 512
    num_q_heads, num_kv_heads, head_dim = 12, 2, 256
    sm_scale = head_dim**-0.5
    rng = np.random.default_rng(7)
    for is_decode in (True, False):
        bs = 4 if is_decode else 1
        q_len = 1 if is_decode else 64
        kv_len = page_size + (7 if is_decode else 64)
        total_tok = bs * q_len
        num_pages = bs * ((kv_len + page_size - 1) // page_size) + 2
        q = jnp.asarray(
            rng.standard_normal((total_tok, num_q_heads, head_dim)) * 1.8, jnp.bfloat16
        )
        k = jnp.asarray(
            rng.standard_normal((total_tok, num_kv_heads, head_dim)) * 1.8, kv_dtype
        )
        v = jnp.asarray(
            rng.standard_normal((total_tok, num_kv_heads, head_dim)) * 0.5, kv_dtype
        )
        cache_shape = rpa_v3.get_kv_cache_shape(
            num_pages, page_size, num_kv_heads, head_dim, kv_dtype
        )
        kv_cache = jnp.asarray(rng.standard_normal(cache_shape) * 0.5, kv_dtype)
        kv_lens = jnp.full((bs,), kv_len, jnp.int32)
        cu_q_lens = jnp.arange(0, (bs + 1) * q_len, q_len, dtype=jnp.int32)
        pages_per_seq = (kv_len + page_size - 1) // page_size
        page_indices = jnp.arange(bs * pages_per_seq, dtype=jnp.int32)
        dist = jnp.array([bs, bs, bs] if is_decode else [0, 0, bs], dtype=jnp.int32)
        ref_f32 = _fp32_rpa_ref(
            q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, sm_scale
        )
        out, _ = rpa_v3.ragged_paged_attention(
            q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, sm_scale=sm_scale
        )
        out_f32 = np.asarray(out.astype(jnp.float32))
        assert not np.isnan(out_f32).any()
        rel_l2 = np.linalg.norm(out_f32 - ref_f32) / (np.linalg.norm(ref_f32) + 1e-12)
        assert rel_l2 < 0.025, (
            f"kv={kv_dtype_name} decode={is_decode} rel_l2={rel_l2:.6f}"
        )


@pytest.mark.tpu_test
def test_static_q_len_and_active_bq_chunks_subrange():
    """Verify static_q_len < bq_sz (BS>1) & active_bq_chunks < num_bq_chunks."""
    import jax
    import numpy as np

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    num_q_heads, num_kv_heads, head_dim, page_size = 12, 2, 256, 256
    sm_scale = head_dim**-0.5
    rng = np.random.default_rng(13)
    for use_static, q_len, extra in [
        (True, 64, {"chunk_prefill_size": 64, "p_block_sizes": (256, 256, 128, 256)}),
        (False, 128, {"m_block_sizes": (256, 256, 32, 256)}),
    ]:
        bs, kv_len = 2, page_size + q_len
        total_tok = bs * q_len
        pages_per_seq = (kv_len + page_size - 1) // page_size
        num_pages = bs * pages_per_seq + 2
        q = jnp.asarray(
            rng.standard_normal((total_tok, num_q_heads, head_dim)) * 0.25, jnp.bfloat16
        )
        k = jnp.asarray(
            rng.standard_normal((total_tok, num_kv_heads, head_dim)) * 0.25,
            jnp.bfloat16,
        )
        v = jnp.asarray(
            rng.standard_normal((total_tok, num_kv_heads, head_dim)) * 0.25,
            jnp.bfloat16,
        )
        cache_shape = rpa_v3.get_kv_cache_shape(
            num_pages, page_size, num_kv_heads, head_dim, jnp.bfloat16
        )
        kv_cache = jnp.asarray(rng.standard_normal(cache_shape) * 0.25, jnp.bfloat16)
        kv_lens = jnp.full((bs,), kv_len, jnp.int32)
        cu_q_lens = jnp.arange(0, (bs + 1) * q_len, q_len, dtype=jnp.int32)
        page_indices = jnp.arange(bs * pages_per_seq, dtype=jnp.int32)
        dist = jnp.array([0, bs, bs] if use_static else [0, 0, bs], dtype=jnp.int32)
        ref_f32 = _fp32_rpa_ref(
            q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist, sm_scale
        )
        out, _ = rpa_v3.ragged_paged_attention(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            sm_scale=sm_scale,
            **extra,
        )
        out_f32 = np.asarray(out.astype(jnp.float32))
        assert not np.isnan(out_f32).any()
        rel_l2 = np.linalg.norm(out_f32 - ref_f32) / (np.linalg.norm(ref_f32) + 1e-12)
        assert rel_l2 < 0.01, f"use_static={use_static} rel_l2={rel_l2:.6f}"


@pytest.mark.tpu_test
@pytest.mark.parametrize("break_seq", [None, 3])
def test_shared_prefix_static_verify_parity_and_xtalk(break_seq):
    """High-logit-variance q_scale=None parity for shared-prefix static verify,
    including an odd leading 1-token decode segment and mid-batch prefix break."""
    import jax
    import numpy as np

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    nd, nv, kp1, page = 1, 7, 4, 256
    ns, mnt = nd + nv, 32
    kv_lens = [300] + [page * 4 + 13 + i * 7 for i in range(nv)]
    qlens = [1] * nd + [kp1] * nv
    total_tok = sum(qlens)
    pps = max((kl + page - 1) // page for kl in kv_lens)
    sm_scale = 256**-0.5
    rng = np.random.default_rng(29)
    q_np = rng.standard_normal((mnt, 12, 256)).astype(np.float32)
    k_np = rng.standard_normal((mnt, 2, 256)).astype(np.float32)
    v_np = (rng.standard_normal((mnt, 2, 256)) * 0.5).astype(np.float32)
    q_np[:total_tok, :, :16] += np.linspace(-1.5, 1.5, total_tok)[:, None, None]
    k_np[:total_tok, :, :16] += np.linspace(1.5, -1.5, total_tok)[:, None, None]
    pidx = np.zeros(ns * pps, dtype=np.int32)
    shared_pages = 3
    nxt = shared_pages
    for s in range(ns):
        for p in range(pps):
            if s >= nd and p < shared_pages and s != break_seq:
                pidx[s * pps + p] = p
            else:
                pidx[s * pps + p] = nxt
                nxt += 1
    c_shape = rpa_v3.get_kv_cache_shape(nxt + 2, page, 2, 256, jnp.float8_e4m3fn)
    c_np = (rng.standard_normal(c_shape) * 0.9).astype(np.float32)
    c_np[: nxt + 2, 0, :, :, :16] *= 2.2
    q = jnp.asarray(q_np, jnp.bfloat16)
    k = jnp.asarray(k_np, jnp.float8_e4m3fn)
    v = jnp.asarray(v_np, jnp.float8_e4m3fn)
    cache = jnp.asarray(c_np, jnp.float8_e4m3fn)
    kvl = jnp.asarray(kv_lens, jnp.int32)
    cu = jnp.asarray([0, *np.cumsum(qlens).tolist()], jnp.int32)
    dist = jnp.asarray([nd, ns, ns], jnp.int32)
    cp = lambda x: jnp.array(x, copy=True)  # noqa: E731
    o_off, c_off = rpa_v3.ragged_paged_attention(
        cp(q),
        cp(k),
        cp(v),
        cp(cache),
        kvl,
        jnp.asarray(pidx),
        cu,
        dist,
        sm_scale=sm_scale,
        chunk_prefill_size=kp1,
        share_decode_prefix=False,
    )
    o_on, c_on = rpa_v3.ragged_paged_attention(
        cp(q),
        cp(k),
        cp(v),
        cp(cache),
        kvl,
        jnp.asarray(pidx),
        cu,
        dist,
        sm_scale=sm_scale,
        chunk_prefill_size=kp1,
        share_decode_prefix=True,
    )
    np.testing.assert_array_equal(
        np.asarray(o_on[:total_tok], np.float32),
        np.asarray(o_off[:total_tok], np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(c_on, np.float32), np.asarray(c_off, np.float32)
    )


def test_shared_prefix_static_verify_mnt128_block_sizes():
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):
        for kv_dtype, page_size, exp_64, exp_128 in [
            (jnp.float8_e4m3fn, 1600, 6400, 6400),
            (jnp.float8_e4m3fn, 1664, 6656, 6656),
            (jnp.float8_e4m3fn, 1792, 7168, 7168),
            (jnp.bfloat16, 800, 3200, 3200),
            (jnp.bfloat16, 1024, 4096, 4096),
        ]:
            pps = (262144 + page_size - 1) // page_size
            common = dict(
                q_dtype=jnp.bfloat16,
                kv_dtype=kv_dtype,
                actual_num_q_heads=12,
                actual_num_kv_heads=2,
                head_dim=256,
                page_size=page_size,
                max_num_seqs=64,
                pages_per_seq=pps,
                case=rpa_v3.RpaCase.PREFILL,
                share_decode_prefix=True,
                static_q_len=4,
            )
            bs64 = rpa_v3.get_default_block_sizes(max_num_tokens=64, **common)
            bs128 = rpa_v3.get_default_block_sizes(max_num_tokens=128, **common)
            bs256 = rpa_v3.get_default_block_sizes(max_num_tokens=256, **common)
            assert bs64["bkv_sz"] == exp_64
            assert bs128["bkv_sz"] == exp_128
            assert bs256["bkv_sz"] == exp_64


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("kv_dtype", "page_size"),
    [
        (jnp.float8_e4m3fn, 1664),
        (jnp.bfloat16, 1024),
    ],
)
def test_shared_prefix_static_verify_mnt128_parity(kv_dtype, page_size):
    """Bit-exact parity for shared-prefix static verify at mnt=128 (BS=32, K=3)."""
    import jax
    import numpy as np

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    bs, kp1, mnt = 32, 4, 128
    kv_lens = [page_size * 6 + 11 + i for i in range(bs)]
    qlens = [kp1] * bs
    total_tok = sum(qlens)
    pps = max((kl + page_size - 1) // page_size for kl in kv_lens)
    sm_scale = 256**-0.5
    rng = np.random.default_rng(43)
    q = jnp.asarray(rng.standard_normal((mnt, 12, 256)) * 1.85, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((mnt, 2, 256)) * 1.85, kv_dtype)
    v = jnp.asarray(rng.standard_normal((mnt, 2, 256)) * 0.5, kv_dtype)
    shared_pages = 5
    pidx = np.zeros(64 * pps, dtype=np.int32)
    nxt = shared_pages
    for s in range(bs):
        for p in range(pps):
            if p < shared_pages:
                pidx[s * pps + p] = p
            else:
                pidx[s * pps + p] = nxt
                nxt += 1
    c_shape = rpa_v3.get_kv_cache_shape(nxt + 2, page_size, 2, 256, kv_dtype)
    cache = jnp.asarray(rng.standard_normal(c_shape) * 1.85, kv_dtype)
    kvl = jnp.zeros((64,), jnp.int32).at[:bs].set(jnp.asarray(kv_lens, jnp.int32))
    cu = (
        jnp.zeros((65,), jnp.int32)
        .at[1 : bs + 1]
        .set(jnp.asarray(np.cumsum(qlens), jnp.int32))
    )
    cu = cu.at[bs + 1 :].set(total_tok)
    dist = jnp.asarray([0, bs, bs], jnp.int32)
    cp = lambda x: jnp.array(x, copy=True)  # noqa: E731
    o_off, c_off = rpa_v3.ragged_paged_attention(
        cp(q),
        cp(k),
        cp(v),
        cp(cache),
        kvl,
        jnp.asarray(pidx),
        cu,
        dist,
        sm_scale=sm_scale,
        chunk_prefill_size=kp1,
        share_decode_prefix=False,
    )
    o_on, c_on = rpa_v3.ragged_paged_attention(
        cp(q),
        cp(k),
        cp(v),
        cp(cache),
        kvl,
        jnp.asarray(pidx),
        cu,
        dist,
        sm_scale=sm_scale,
        chunk_prefill_size=kp1,
        share_decode_prefix=True,
    )
    np.testing.assert_array_equal(
        np.asarray(o_on[:total_tok], np.float32),
        np.asarray(o_off[:total_tok], np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(c_on, np.float32), np.asarray(c_off, np.float32)
    )


def test_empty_case_cond_gated_below_4096_on_tpu():
    import jax

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    page_size, num_pages = 1600, 16
    cache = jnp.zeros((num_pages, page_size, 1, 4, 256), dtype=jnp.float8_e4m3fn)
    block_tables = jnp.arange(128 * 8, dtype=jnp.int32) % num_pages
    dist = jnp.asarray([0, 0, 1], dtype=jnp.int32)

    for m_tok, expect_cond in [(512, True), (4096, False)]:
        q = jnp.zeros((m_tok, 12, 256), dtype=jnp.bfloat16)
        k = jnp.zeros((m_tok, 2, 256), dtype=jnp.float8_e4m3fn)
        v = jnp.zeros((m_tok, 2, 256), dtype=jnp.float8_e4m3fn)
        kvl = jnp.asarray([m_tok] + [0] * 127, dtype=jnp.int32)
        qsl = jnp.asarray([0] + [m_tok] * 128, dtype=jnp.int32)
        hlo = (
            jax.jit(
                lambda q, k, v, c, kvl, bt, qsl, d: rpa_v3.ragged_paged_attention(
                    q, k, v, c, kvl, bt, qsl, d, sm_scale=256**-0.5
                )
            )
            .lower(q, k, v, cache, kvl, block_tables, qsl, dist)
            .compile()
            .as_text()
        )
        assert ("conditional(" in hlo) is expect_cond


@pytest.mark.tpu_test
def test_shared_prefix_static_verify_unpadded_odd_start_parity():
    """Verify unpadded 6-head shared static verify and odd start_seq fallback."""
    import jax
    import numpy as np

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    page_size, mnt, n_dec, n_ver, kp1 = 1664, 64, 3, 12, 4
    qlens = [1] * n_dec + [kp1] * n_ver
    total_tok = sum(qlens)
    bs = n_dec + n_ver
    kv_lens = [page_size * 4 + 17 + i for i in range(bs)]
    pps = max((kl + page_size - 1) // page_size for kl in kv_lens)
    rng = np.random.default_rng(77)
    q = jnp.asarray(rng.standard_normal((mnt, 12, 256)) * 1.2, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((mnt, 2, 256)) * 1.2, jnp.float8_e4m3fn)
    v = jnp.asarray(rng.standard_normal((mnt, 2, 256)) * 0.5, jnp.float8_e4m3fn)
    shared_pages = 3
    pidx = np.zeros(64 * pps, dtype=np.int32)
    nxt = shared_pages
    for s in range(bs):
        for p in range(pps):
            if p < shared_pages:
                pidx[s * pps + p] = p
            else:
                pidx[s * pps + p] = nxt
                nxt += 1
    c_shape = rpa_v3.get_kv_cache_shape(nxt + 2, page_size, 2, 256, jnp.float8_e4m3fn)
    cache = jnp.asarray(rng.standard_normal(c_shape) * 1.2, jnp.float8_e4m3fn)
    kvl = jnp.zeros((64,), jnp.int32).at[:bs].set(jnp.asarray(kv_lens, jnp.int32))
    cu = (
        jnp.zeros((65,), jnp.int32)
        .at[1 : bs + 1]
        .set(jnp.asarray(np.cumsum(qlens), jnp.int32))
    )
    cu = cu.at[bs + 1 :].set(total_tok)
    dist = jnp.asarray([n_dec, bs, bs], jnp.int32)
    cp = lambda x: jnp.array(x, copy=True)  # noqa: E731
    o_off, c_off = rpa_v3.ragged_paged_attention(
        cp(q),
        cp(k),
        cp(v),
        cp(cache),
        kvl,
        jnp.asarray(pidx),
        cu,
        dist,
        sm_scale=256**-0.5,
        chunk_prefill_size=kp1,
        share_decode_prefix=False,
    )
    o_on, c_on = rpa_v3.ragged_paged_attention(
        cp(q),
        cp(k),
        cp(v),
        cp(cache),
        kvl,
        jnp.asarray(pidx),
        cu,
        dist,
        sm_scale=256**-0.5,
        chunk_prefill_size=kp1,
        share_decode_prefix=True,
    )
    np.testing.assert_array_equal(
        np.asarray(o_on[:total_tok], np.float32),
        np.asarray(o_off[:total_tok], np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(c_on, np.float32), np.asarray(c_off, np.float32)
    )
    # Verify q_exec is NOT padded from 3 to 4 on the q_packing dim for verify.
    hlo = (
        jax.jit(
            lambda q_, k_, v_, c_, kvl_, bt_, cu_, d_: rpa_v3.ragged_paged_attention(
                q_,
                k_,
                v_,
                c_,
                kvl_,
                bt_,
                cu_,
                d_,
                sm_scale=256**-0.5,
                chunk_prefill_size=kp1,
                share_decode_prefix=True,
            )
        )
        .lower(q, k, v, cache, kvl, jnp.asarray(pidx), cu, dist)
        .compile()
        .as_text()
    )
    assert "bf16[2,64,3,2,256]" in hlo
    assert "bf16[2,64,4,2,256]" not in hlo


@pytest.mark.tpu_test
@pytest.mark.parametrize("page_size", [1600, 1664])
def test_prefill_diag_subchunk_unaligned_multiseq_parity(page_size):
    """Verify causal diagonal sub-chunking and 6400/1280 tiling vs FP32 ref."""
    import jax
    import numpy as np

    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    qls = [317, 1024, 513]
    kvls = [317, 7123, page_size * 4 + 1]
    tot = sum(qls)
    mnt = ((tot + 255) // 256) * 256
    pps = max((kl + page_size - 1) // page_size for kl in kvls)
    rng = np.random.default_rng(123)
    bt_np = np.zeros(8 * pps, dtype=np.int32)
    nxt = 0
    for s, kl in enumerate(kvls):
        n_p = (kl + page_size - 1) // page_size
        bt_np[s * pps : s * pps + n_p] = np.arange(nxt, nxt + n_p)
        nxt += n_p
    c_shape = rpa_v3.get_kv_cache_shape(nxt + 2, page_size, 2, 256, jnp.float8_e4m3fn)
    cache = jnp.asarray(rng.standard_normal(c_shape) * 1.5, jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((mnt, 12, 256)) * 1.5, jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((mnt, 2, 256)) * 1.5, jnp.float8_e4m3fn)
    v = jnp.asarray(rng.standard_normal((mnt, 2, 256)) * 0.5, jnp.float8_e4m3fn)
    kvl = jnp.zeros((8,), jnp.int32).at[: len(kvls)].set(jnp.asarray(kvls, jnp.int32))
    cu = (
        jnp.full((9,), tot, jnp.int32)
        .at[0]
        .set(0)
        .at[1 : len(kvls) + 1]
        .set(jnp.asarray(np.cumsum(qls), jnp.int32))
    )
    dist = jnp.asarray([0, 0, len(kvls)], jnp.int32)
    sm_scale = 256**-0.5
    ref = _fp32_rpa_ref(q, k, v, cache, kvl, jnp.asarray(bt_np), cu, dist, sm_scale)
    out, _ = rpa_v3.ragged_paged_attention(
        q, k, v, cache, kvl, jnp.asarray(bt_np), cu, dist, sm_scale=sm_scale
    )
    out_f32 = np.asarray(out[:tot], np.float32)
    assert not np.isnan(out_f32).any()
    rel_l2 = np.linalg.norm(out_f32 - ref) / (np.linalg.norm(ref) + 1e-12)
    assert rel_l2 < 0.025, f"page_size={page_size} rel_l2={rel_l2:.6f}"


def test_p1664_4page_512_promotion_guards():
    """Verify 4*1664/512 tiling requires max_kv >= 4*page_size and <=7 MiB bkv."""
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):
        short = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.float8_e4m3fn,
            12,
            2,
            256,
            1664,
            2048,
            32,
            3,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert (short["bkv_sz"], short["bkv_csz"]) == (3328, 1664)
        wide_kv = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.float8_e4m3fn,
            16,
            4,
            256,
            1664,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert (wide_kv["bkv_sz"], wide_kv["bkv_csz"]) == (3328, 1664)
        no_blk = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.float8_e4m3fn,
            12,
            2,
            256,
            1664,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
            allow_blocked_bf16=False,
        )
        assert (no_blk["bkv_sz"], no_blk["bkv_csz"]) == (3328, 1664)
        f32_q = rpa_v3.get_default_block_sizes(
            jnp.float32,
            jnp.float8_e4m3fn,
            12,
            2,
            256,
            1664,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert (f32_q["bkv_sz"], f32_q["bkv_csz"]) == (3328, 1664)


@pytest.mark.parametrize(
    ("page_size", "expected_base", "expected_opt"),
    [
        (800, (512, 1600, 128, 800), (192, 6400, 64, 1280)),
        (832, (512, 1664, 128, 832), (256, 6656, 64, 512)),
    ],
)
def test_bf16_8page_promotion_guards(page_size, expected_base, expected_opt):
    """Verify BF16 8-page promotion guards and small-bucket divisibility."""
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):

        def _tup(d):
            return (d["bq_sz"], d["bkv_sz"], d["bq_csz"], d["bkv_csz"])

        opt = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            12,
            2,
            256,
            page_size,
            16384,
            128,
            328,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert _tup(opt) == expected_opt

        # Short max_kv (< 8 pages) stays on 2-page baseline.
        short = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            12,
            2,
            256,
            page_size,
            2048,
            32,
            7,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert _tup(short) == expected_base

        # Wider KV or Q head counts stay on 2-page baseline for VMEM headroom.
        wide_kv = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            12,
            4,
            256,
            page_size,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert (wide_kv["bkv_sz"], wide_kv["bkv_csz"]) == expected_base[1::2]
        wide_q = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            16,
            2,
            256,
            page_size,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert _tup(wide_q) == expected_base

        # Disabling allow_blocked_bf16 or using float32 queries stays on baseline.
        no_blk = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.bfloat16,
            12,
            2,
            256,
            page_size,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
            allow_blocked_bf16=False,
        )
        assert _tup(no_blk) == expected_base
        f32_q = rpa_v3.get_default_block_sizes(
            jnp.float32,
            jnp.bfloat16,
            12,
            2,
            256,
            page_size,
            8192,
            32,
            100,
            case=rpa_v3.RpaCase.MIXED,
        )
        assert _tup(f32_q) == expected_base

        # Small and large serving buckets preserve exact divisibility invariants.
        for mnt in (
            1,
            8,
            16,
            24,
            32,
            48,
            64,
            96,
            128,
            192,
            256,
            384,
            512,
            1024,
            16640,
            19200,
        ):
            d = rpa_v3.get_default_block_sizes(
                jnp.bfloat16,
                jnp.bfloat16,
                12,
                2,
                256,
                page_size,
                mnt,
                128,
                328,
                case=rpa_v3.RpaCase.MIXED,
            )
            assert d["bq_csz"] > 0 and d["bq_sz"] % d["bq_csz"] == 0
            assert d["bkv_sz"] == 8 * page_size and d["bkv_sz"] % d["bkv_csz"] == 0

    # VMEM estimator reflects skip_bkv_stride_pad=True saving exactly 1/3 of bkv.
    padded = rpa_v3.get_vmem_estimate_bytes(
        2, 6, 256, 256, 8 * page_size, jnp.bfloat16, jnp.bfloat16, jnp.bfloat16
    )
    unpadded = rpa_v3.get_vmem_estimate_bytes(
        2,
        6,
        256,
        256,
        8 * page_size,
        jnp.bfloat16,
        jnp.bfloat16,
        jnp.bfloat16,
        skip_bkv_stride_pad=True,
    )
    assert padded - unpadded == 2 * (8 * page_size) * 2 * 256 * 2


def test_v7x_decode_4slot_ring_vmem_and_geometry_guard():
    # 4-slot x 4-page ring matches the 2-slot x 8-page bkv VMEM footprint.
    for kv_dtype, page_size in [(jnp.float8_e4m3fn, 1664), (jnp.bfloat16, 832)]:
        ring4 = rpa_v3.get_vmem_estimate_bytes(
            2,
            6,
            256,
            4,
            4 * page_size,
            jnp.bfloat16,
            kv_dtype,
            jnp.bfloat16,
            skip_bkv_stride_pad=(kv_dtype == jnp.bfloat16),
            num_bkv_bufs=4,
        )
        dbl8 = rpa_v3.get_vmem_estimate_bytes(
            2,
            6,
            256,
            4,
            8 * page_size,
            jnp.bfloat16,
            kv_dtype,
            jnp.bfloat16,
            skip_bkv_stride_pad=(kv_dtype == jnp.bfloat16),
            num_bkv_bufs=2,
        )
        assert ring4 == dbl8
    # Non-2-KV-head geometry keeps full >4-page decode block sizing.
    with mock.patch.object(rpa_v3, "get_tpu_version", return_value=7):
        d_nkv4 = rpa_v3.get_default_block_sizes(
            jnp.bfloat16,
            jnp.float8_e4m3fn,
            16,
            4,
            256,
            512,
            64,
            64,
            512,
            case=rpa_v3.RpaCase.DECODE,
        )
        assert d_nkv4["bkv_sz"] > 4 * 512
