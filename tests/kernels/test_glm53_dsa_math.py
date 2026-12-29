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
"""CPU tests for the GLM-5.3-Flash kpool math (`kernels/glm53_dsa/kpool.py`).

The JAX implementation is compared byte-for-byte against an independent torch
re-implementation of the reference GPU math.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from glm53_dsa_reference import (
    ref_fwht128,
    ref_pool_compress,
    ref_quantize_query,
    ref_records,
    ref_ue8m0_quant,
)

from vllm_torchtpu.kernels.glm53_dsa import kpool
from vllm_torchtpu.kernels.glm53_dsa.selection import gather_index_records
from vllm_torchtpu.kernels.index_selection.fp8.cache import (
    PAGE_ROWS,
    PackedFP8Layout,
    quantize_index_rows,
    read_fp8_records,
    write_fp8_record_words,
    write_fp8_records,
    write_packed_pages,
)

D = kpool.INDEX_HEAD_DIM


def _bf16(x: np.ndarray) -> jax.Array:
    return jnp.asarray(x, jnp.float32).astype(jnp.bfloat16)


def _to_torch(x: jax.Array) -> torch.Tensor:
    if x.dtype == jnp.bfloat16:
        return torch.from_numpy(np.asarray(x.astype(jnp.float32))).to(torch.bfloat16)
    return torch.from_numpy(np.asarray(x))


def _fp8_bytes(x: jax.Array) -> np.ndarray:
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint8))


def _f32_bits(x: jax.Array) -> np.ndarray:
    return np.asarray(x, np.float32).view(np.uint32)


def _edge_rows(rng: np.random.Generator) -> np.ndarray:
    """Rows hitting the quantizer edges: zeros, tiny, huge, scale boundaries."""
    rows = [
        np.zeros(D),
        np.full(D, 1e-30),
        np.full(D, -3e-6),
        rng.standard_normal(D) * 1e-7,
        rng.standard_normal(D) * 1e4,
        rng.standard_normal(D) * 3e30,
        np.eye(D)[5] * 448.0,
        np.eye(D)[7] * -1.75,
        np.eye(D)[9] * 1.75 * 2.0**-20,
        np.eye(D)[0] * 896.0,
        np.linspace(-1, 1, D),
    ]
    # absmax of exactly 448 * 2^m sits on a scale boundary.
    for m in (-12, -3, 0, 5):
        row = rng.standard_normal(D) * 0.1 * 2.0**m
        row[3] = 448.0 * 2.0**m
        rows.append(row)
    return np.stack(rows)


def test_constants():
    assert kpool.topk_buffer_width() == 2176
    assert kpool.tail_ring_size(4, 0) == 4
    assert kpool.tail_ring_size(4, 3) == 8
    assert kpool.tail_ring_size(4, 4) == 8
    assert kpool.tail_ring_size(4, 5) == 16
    assert kpool.INDEX_TOPK_POOLS == 512
    assert np.float32(kpool.INDEXER_WEIGHT_SCALE) == np.float32(1 / 64)


def test_fwht128_matches_hadamard_and_reference():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((16, D)).astype(np.float32)
    got = np.asarray(kpool.fwht128(jnp.asarray(x)))
    # Sylvester Hadamard matrix; the stride-1-first butterflies produce H x.
    h = np.array([[1.0]])
    while h.shape[0] < D:
        h = np.block([[h, h], [h, -h]])
    np.testing.assert_allclose(got, x @ h.T / np.sqrt(D), rtol=1e-5, atol=1e-5)
    # Orthonormal and involutive.
    back = np.asarray(kpool.fwht128(jnp.asarray(got)))
    np.testing.assert_allclose(back, x, rtol=1e-5, atol=1e-5)
    ref = ref_fwht128(torch.from_numpy(x)).numpy()
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize("scale", [1.0, 1e-3, 37.0])
def test_quantize_query_bit_exact(scale):
    rng = np.random.default_rng(1)
    q = _bf16(rng.standard_normal((9, kpool.INDEX_N_HEADS, D)) * scale)
    q8, s = kpool.quantize_query(q)
    rq8, rs = ref_quantize_query(_to_torch(q))
    assert q8.shape == (9, 32, D) and q8.dtype == jnp.float8_e4m3fn
    assert s.shape == (9, 32) and s.dtype == jnp.float32
    np.testing.assert_array_equal(_fp8_bytes(q8), rq8.view(torch.uint8).numpy())
    np.testing.assert_array_equal(_f32_bits(s), rs.numpy().view(np.uint32))


def test_quantize_query_edges_bit_exact():
    rng = np.random.default_rng(2)
    rows = _edge_rows(rng)
    q = _bf16(rows)[:, None, :]
    q8, s = kpool.quantize_query(q)
    rq8, rs = ref_quantize_query(_to_torch(q))
    np.testing.assert_array_equal(_fp8_bytes(q8), rq8.view(torch.uint8).numpy())
    np.testing.assert_array_equal(_f32_bits(s), rs.numpy().view(np.uint32))
    assert not np.isnan(np.asarray(q8.astype(jnp.float32))).any()
    # Zeros take the floored scale 2^ceil(log2(1e-4 / 448)).
    assert float(s[0, 0]) == 2.0**-22
    # Scales are powers of two that bound the rotated absmax by 448.
    x = np.asarray(kpool.fwht128(q).astype(jnp.bfloat16).astype(jnp.float32))
    amax = np.maximum(np.abs(x).max(-1), 1e-4)
    scales = np.asarray(s)
    assert np.all(amax / scales <= 448.0)
    assert np.all(amax / scales > 224.0)
    np.testing.assert_array_equal(np.log2(scales), np.round(np.log2(scales)))


def test_ue8m0_exact_on_all_bf16_magnitudes():
    """Every positive normal bf16 magnitude as a row absmax."""
    bits = np.arange(0x0080, 0x7F80, dtype=np.uint32) << 16
    amax = bits.view(np.float32)
    rows = np.zeros((amax.size, D), np.float32)
    rows[:, 0] = amax
    rows[:, 1] = -amax / 3
    x = _bf16(rows)
    v, s = kpool.ue8m0_quantize(x)
    tv, ts = ref_ue8m0_quant(_to_torch(x).float())
    np.testing.assert_array_equal(_f32_bits(s), ts.numpy().view(np.uint32))
    np.testing.assert_array_equal(_fp8_bytes(v), tv.view(torch.uint8).numpy())
    # The packed-cache quantizer derives the exponent with a float log2, which
    # can land just below an integer when absmax/448 is a power of two. Away
    # from those boundaries both quantizers agree bit for bit.
    rv, rs, _ = quantize_index_rows(x)
    differs = _f32_bits(s) != _f32_bits(rs)
    on_boundary = np.log2(amax / np.float32(448)) % 1 == 0
    assert not (differs & ~on_boundary).any()
    np.testing.assert_array_equal(np.asarray(rs)[differs], 2 * np.asarray(s)[differs])
    same = ~differs
    np.testing.assert_array_equal(_fp8_bytes(v)[same], _fp8_bytes(rv)[same])


def test_indexer_weights():
    rng = np.random.default_rng(3)
    w = rng.standard_normal((5, 32)).astype(np.float32)
    s = (2.0 ** rng.integers(-20, 2, (5, 32))).astype(np.float32)
    got = np.asarray(kpool.indexer_weights(jnp.asarray(w), jnp.asarray(s)))
    expected = torch.from_numpy(w).unsqueeze(-1) * torch.from_numpy(s)[..., None]
    expected = (expected * (128**-0.5 * 32**-0.5)).squeeze(-1).numpy()
    np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(got, w * s / 64)


def _pool_inputs(rng, n, k_scale=1.0, gate_scale=2.0):
    k = _bf16(rng.standard_normal((n, kpool.INDEX_KPOOL, D)) * k_scale)
    gate = _bf16(rng.standard_normal((n, kpool.INDEX_KPOOL, D)) * gate_scale)
    ape = jnp.asarray(rng.standard_normal((kpool.INDEX_KPOOL, D)) * 0.5, jnp.float32)
    return k, gate, ape


@pytest.mark.parametrize("k_scale,gate_scale", [(1.0, 2.0), (1e-3, 30.0), (50.0, 0.1)])
def test_pool_compress_records_bit_exact(k_scale, gate_scale):
    rng = np.random.default_rng(4)
    k, gate, ape = _pool_inputs(rng, 64, k_scale, gate_scale)
    pooled = kpool.pool_compress(k, gate, ape)
    ref = ref_pool_compress(_to_torch(k), _to_torch(gate), _to_torch(ape))
    np.testing.assert_array_equal(
        np.asarray(pooled.astype(jnp.float32)).view(np.uint32),
        ref.float().numpy().view(np.uint32),
    )
    values, scales = kpool.ue8m0_quantize(pooled)
    ref_bytes, ref_scale_bits = ref_records(ref)
    np.testing.assert_array_equal(_fp8_bytes(values), ref_bytes)
    np.testing.assert_array_equal(_f32_bits(scales), ref_scale_bits)


def test_pool_compress_edges():
    rng = np.random.default_rng(5)
    k = np.zeros((6, 4, D))
    k[1] = 1e-30
    k[2] = rng.standard_normal((4, D)) * 1e30
    k[3] = rng.standard_normal((4, D)) * 1e-6
    k[4, 2] = 448.0
    k[5] = rng.standard_normal((4, D))
    gate = rng.standard_normal((6, 4, D)) * 3
    gate[5, 1] = 1e4  # one token dominates the softmax
    k, gate = _bf16(k), _bf16(gate)
    ape = jnp.zeros((4, D), jnp.float32)
    pooled = kpool.pool_compress(k, gate, ape)
    ref = ref_pool_compress(_to_torch(k), _to_torch(gate), _to_torch(ape))
    values, scales = kpool.ue8m0_quantize(pooled)
    ref_bytes, ref_scale_bits = ref_records(ref)
    np.testing.assert_array_equal(_fp8_bytes(values), ref_bytes)
    np.testing.assert_array_equal(_f32_bits(scales), ref_scale_bits)
    assert np.isfinite(np.asarray(values.astype(jnp.float32))).all()
    assert float(scales[0]) == 2.0**-22


def test_layernorm_before_pooling_matters():
    """Negative control: LayerNorm after pooling yields different records."""
    rng = np.random.default_rng(6)
    raw = rng.standard_normal((8, 4, D)).astype(np.float32) * 3 + 1
    gate = _bf16(rng.standard_normal((8, 4, D)))
    ape = jnp.zeros((4, D), jnp.float32)

    def layer_norm(x):
        x = torch.from_numpy(np.asarray(x, np.float32))
        return torch.nn.functional.layer_norm(x, (D,), eps=1e-6).numpy()

    before = kpool.pool_compress(_bf16(layer_norm(raw)), gate, ape)
    pooled_raw = kpool.pool_compress(_bf16(raw), gate, ape).astype(jnp.float32)
    # Undo the rotation, normalize, rotate back: LN applied after pooling.
    unrotated = np.asarray(kpool.fwht128(pooled_raw))
    after = kpool.fwht128(jnp.asarray(layer_norm(unrotated))).astype(jnp.bfloat16)
    b_vals, _ = kpool.ue8m0_quantize(before)
    a_vals, _ = kpool.ue8m0_quantize(after)
    assert (_fp8_bytes(b_vals) != _fp8_bytes(a_vals)).mean() > 0.5


def test_pack_unpack_and_packed_cache_roundtrip():
    rng = np.random.default_rng(7)
    k, gate, ape = _pool_inputs(rng, 20)
    pooled = kpool.pool_compress(k, gate, ape)
    values, scales = kpool.ue8m0_quantize(pooled)
    words = kpool.pack_index_records(values, scales)
    assert words.shape == (20, kpool.RECORD_WORDS) and words.dtype == jnp.int32
    v2, s2 = kpool.unpack_index_records(words)
    np.testing.assert_array_equal(_fp8_bytes(v2), _fp8_bytes(values))
    np.testing.assert_array_equal(_f32_bits(s2), _f32_bits(scales))

    # The packed cache writer quantizes the same bf16 keys to the same words.
    layout = PackedFP8Layout(pages=4, page_size=128)
    bank = jnp.zeros((layout.pages * layout.page_rows, 128), jnp.int32)
    records = jnp.asarray(rng.permutation(4 * 128)[:20], jnp.int32)
    (written,) = write_fp8_record_words((bank,), records, words, layout)
    # Away from scale boundaries the key-quantizing writer stores the same words.
    (from_keys,) = write_fp8_records((bank,), records, pooled, layout)
    np.testing.assert_array_equal(np.asarray(from_keys), np.asarray(written))
    got, valid = gather_index_records((written,), records, layout)
    assert bool(valid.all())
    np.testing.assert_array_equal(np.asarray(got), np.asarray(words))
    decoded = read_fp8_records((written,), records, layout)
    expected = (values.astype(jnp.float32) * scales[:, None]).astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(decoded.astype(jnp.float32)),
        np.asarray(expected.astype(jnp.float32)),
    )


@pytest.mark.parametrize("bank_dtype", [jnp.int32, jnp.uint32])
def test_packed_page_writer_interpret_matches_scatter(bank_dtype):
    """The TPU page-merge writer, in Pallas interpret mode, matches the scatter.

    Both writers store the same bits into an int32 or a uint32 bank.
    """
    rng = np.random.default_rng(8)
    layout = PackedFP8Layout(pages=6, page_size=128)
    signed = jnp.asarray(
        rng.integers(-(2**31), 2**31 - 1, (layout.pages * layout.page_rows, 128)),
        jnp.int32,
    )
    bank = jax.lax.bitcast_convert_type(signed, bank_dtype)
    records = jnp.asarray(
        np.concatenate([rng.permutation(6 * 128)[:40], [-1, -1]]), jnp.int32
    )
    keys = _bf16(rng.standard_normal((records.size, 128)))
    values = kpool.pack_index_records(*kpool.ue8m0_quantize(keys))
    (expected,) = write_fp8_record_words((signed,), records, values, layout)
    (scattered,) = write_fp8_record_words((bank,), records, values, layout)
    assert scattered.dtype == bank_dtype
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(scattered, jnp.int32)),
        np.asarray(expected),
    )
    got_words, _ = gather_index_records((scattered,), records, layout)
    np.testing.assert_array_equal(
        np.asarray(got_words)[:40], np.asarray(values.astype(jnp.int32))[:40]
    )
    valid = records >= 0
    safe = jnp.maximum(records, 0)
    bases = jnp.where(valid, (safe // layout.page_size) * layout.page_stride, -1)
    (got,) = write_packed_pages(
        (bank,), bases, safe % layout.page_size, values, interpret=True
    )
    assert values.shape[1] == PAGE_ROWS
    assert got.dtype == bank_dtype
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got, jnp.int32)), np.asarray(expected)
    )
