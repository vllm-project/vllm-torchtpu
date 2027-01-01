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
"""CSA2 gather-overlap pipeline, KV cache publication, and SWA word-pool tests."""

import re
from unittest.mock import patch

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
    decode_preparation as prep,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.cache import (
    encode_csa2_kv,
    gather_csa2_kv_sc,
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.csa2 import csa2
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.paged_swa import (
    _pack_adjacent,
    _pack_native,
    _padded_quarter_block,
    swa_word_pages,
    write_swa_word_pool,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)


@pytest.fixture
def sparsecore_device():
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 pipeline requires a TPU with SparseCore")
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("CSA2 pipeline requires SparseCore")


def _apply_packed(
    pool: np.ndarray,
    ids: np.ndarray,
    words: np.ndarray,
    masks: np.ndarray,
    offset: int = 0,
) -> np.ndarray:
    """CPU reference for `_publish_packed`'s RMW with wrap-around masks."""
    out = pool.copy()
    mask_rows = masks.shape[0]
    for i, row in enumerate(ids):
        if row < 0:
            continue
        target = int(row) + offset
        if 0 <= target < out.shape[0]:
            mask = masks[i % mask_rows]
            out[target] = (out[target] & ~mask) | words[i]
    return out


def _expected_swa_word_pool(original, records, values, page_size, shift=0):
    bits = values.view(np.uint16).astype(np.uint32)
    expected = original.copy().view(np.uint32).reshape(-1, 512)
    for record, word in zip(records, bits, strict=True):
        if record >= page_size:
            shifted = int(record) + shift
            half = (shifted % 2) * 16
            mask = np.uint32(65535 << half)
            expected[shifted // 2] = (expected[shifted // 2] & ~mask) | (word << half)
    return expected.view(np.int32).reshape(original.shape)


# ---------------------------------------------------------------------------
# CPU tests: chunk sizing, main-record preparation, SWA adjacent packing
# ---------------------------------------------------------------------------


def test_gather_chunk_size_splits_only_measured_small_buckets():
    # The 288-query decode bucket was measured faster in 96-row chunks; other
    # buckets up to 512 queries stay one chunk, larger ones use 128 rows.
    assert csa2_gather_chunk_size(288) == 96
    for tokens in (1, 6, 128, 144, 287, 289, 512):
        assert csa2_gather_chunk_size(tokens) == tokens
    for tokens in (513, 2048, 8192):
        assert csa2_gather_chunk_size(tokens) == 128


@pytest.mark.parametrize("non_causal", [False, True])
def test_swa_metadata_strided_pages_and_empty_request(non_causal):
    # First request straddles pages 4/5. At position 159, one extra
    # noncausal history token brings page 0 back into the window.
    metadata, bounds, records = prepare_swa_metadata(
        jnp.arange(1, 19, dtype=jnp.int32).reshape(3, 6),
        jnp.array([0, 3, 3, 5], jnp.int32),
        jnp.array([159, 160, 161, 0, 1, 0, 0], jnp.int32),
        jnp.array([72, 0, 0], jnp.int32),
        page_size=32,
        page_stride=64,
        row_offset=32,
        non_causal=non_causal,
    )
    first = [0, 72, 3, 5, 7, 9, 11, 13] if non_causal else [32, 72, 5, 7, 9, 11, 13, 0]
    np.testing.assert_array_equal(metadata, [first, [0] * 8, [0, 0, 27, 0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(
        bounds, [[31 if non_causal else 32, 162], [0, 0], [0, 2]]
    )
    np.testing.assert_array_equal(records, [383, 416, 417, 864, 865, -1, -1])


def test_encode_csa2_kv_round_trip_and_attention_error():
    """Bound per-record FP8 quantization error against BF16 latents and attention."""
    rng = np.random.default_rng(42)
    latents = jnp.asarray(rng.standard_normal((1024, 512)) * 0.5, jnp.bfloat16)
    words, scales = encode_csa2_kv(latents)
    w = np.asarray(words).view(np.uint32)
    planes = np.stack([(w >> (8 * g)).astype(np.uint8) for g in range(4)], axis=1)
    decoded = (
        planes.view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(-1, 512)
        * np.asarray(scales)[:, None]
    )
    ref = np.asarray(latents, np.float32)
    rel_l2 = np.linalg.norm(decoded - ref, axis=1) / np.linalg.norm(ref, axis=1)
    assert float(rel_l2.mean()) < 0.03
    assert float(rel_l2.max()) < 0.04

    tokens, heads, kv_len = 16, 64, 512
    q_f32 = np.asarray(
        jnp.asarray(rng.standard_normal((tokens, heads, 512)) * 0.2, jnp.bfloat16),
        np.float32,
    )
    kv_bf16 = jnp.asarray(
        rng.standard_normal((tokens, kv_len, 512)) * 0.2, jnp.bfloat16
    )
    w_kv, s_kv = encode_csa2_kv(kv_bf16.reshape(-1, 512))
    w_np = np.asarray(w_kv).view(np.uint32)
    kv_planes = np.stack([(w_np >> (8 * g)).astype(np.uint8) for g in range(4)], axis=1)
    kv_deq = kv_planes.view(ml_dtypes.float8_e4m3fn).astype(np.float32).reshape(
        tokens, kv_len, 512
    ) * np.asarray(s_kv).reshape(tokens, kv_len, 1)
    sink = np.linspace(-1.0, 1.0, heads, dtype=np.float32)

    def attend(kv):
        logits = np.einsum("thd,tkd->thk", q_f32, kv) / np.sqrt(512.0)
        m = np.maximum(logits.max(axis=-1), sink[None, :])
        p = np.exp(logits - m[..., None])
        p /= (p.sum(axis=-1) + np.exp(sink[None, :] - m))[..., None]
        return np.einsum("thk,tkd->thd", p, kv)

    out_ref = attend(np.asarray(kv_bf16, np.float32))
    out_fp8 = attend(kv_deq)
    attn_rel_l2 = np.linalg.norm(out_fp8 - out_ref) / np.linalg.norm(out_ref)
    assert float(attn_rel_l2) < 0.035


@pytest.mark.parametrize("width", [64, 512])
def test_prepare_main_records_native_matches_numpy_reference(width):
    _check_main_records(width, np.array([0, 0, 5, 11, 12], np.int32), 15)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "fused,page_size",
    [(False, 128), (True, 128), (True, 64)],
)
def test_prepare_main_records_tpu(sparsecore_device, fused, page_size):
    if problem := prep.tpu_version_problem():
        pytest.skip(problem)
    from vllm_torchtpu.kernels.deepseek_v4.core_attention import sparse_mla

    starts = np.arange(17, dtype=np.int32) * 6
    starts[-1] -= 3
    mode = prep.FusionMode.REQUIRE if fused else prep.FusionMode.OFF
    with (
        patch.object(prep, "main_records_call", wraps=prep.main_records_call) as matrix,
        patch.object(
            sparse_mla, "gather_page_ids", wraps=sparse_mla.gather_page_ids
        ) as gather,
    ):
        _check_main_records(512, starts, 96, page_size, fusion_mode=mode)
        assert matrix.called == fused
        assert gather.called != fused


def _check_main_records(
    width, starts, tokens, page_size=128, fusion_mode=prep.FusionMode.AUTO
):
    rng = np.random.default_rng(19)
    requests, cols = len(starts) - 1, prep.MAIN_RECORD_MAX_COLUMNS
    physical_pages = rng.integers(1, 1 << 23, (requests, cols), dtype=np.int32)
    # Use all four byte limbs without exceeding signed int32 record IDs.
    physical_pages[:, -1] = 0x01020304 if page_size == 64 else 0x010203
    selected = np.full((tokens, width), -1, dtype=np.int32)
    for t in range(tokens):
        valid_count = int(rng.integers(0, width + 1))
        if valid_count:
            selected[t, :valid_count] = rng.integers(
                0, cols * page_size, valid_count, dtype=np.int32
            )
    # Cross the first 128-column boundary and reach the last partial chunk.
    selected[0, :4] = [0, 128 * page_size - 1, 128 * page_size, cols * page_size - 1]
    got_records, got_counts = prepare_main_records(
        jnp.asarray(selected),
        jnp.asarray(physical_pages),
        jnp.asarray(starts),
        page_size=page_size,
        fusion_mode=fusion_mode,
    )
    expected_records = np.full((tokens, 512), -1, dtype=np.int32)
    expected_counts = np.zeros(tokens, dtype=np.int32)
    for r in range(requests):
        for t in range(int(starts[r]), int(starts[r + 1])):
            row = selected[t]
            valid = row >= 0
            expected_counts[t] = int(valid.sum())
            for k, sel in enumerate(row):
                if sel >= 0:
                    expected_records[t, k] = (
                        int(physical_pages[r, sel // page_size]) * page_size
                        + int(sel) % page_size
                    )
    np.testing.assert_array_equal(np.asarray(got_records), expected_records)
    np.testing.assert_array_equal(np.asarray(got_counts), expected_counts)


@pytest.mark.parametrize("shift", [0, 128])
def test_pack_adjacent_matches_pack_native_cpu(shift):
    page_size, rows = 64, 16384
    capacity = rows // 2
    effective_capacity = capacity - shift
    rng = np.random.default_rng(29)
    original = rng.integers(-(1 << 31), 1 << 31, (rows, 128), dtype=np.int32)
    records = np.array(
        [
            -1,
            0,
            63,
            64,
            65,
            67,
            70,
            192,
            193,
            effective_capacity - 1,
            effective_capacity,
        ],
        np.int32,
    )
    values = np.asarray(
        jnp.asarray(rng.standard_normal((len(records), 512)), jnp.bfloat16)
    )
    padded = _padded_quarter_block(len(records), lanes=16, cores=32)
    adj_ids, adj_words, adj_masks = _pack_adjacent(
        jnp.asarray(records),
        jnp.asarray(values),
        effective_capacity,
        page_size,
        padded,
    )
    nat_ids, nat_words, nat_masks = _pack_native(
        jnp.asarray(records),
        jnp.asarray(values),
        effective_capacity,
        page_size,
    )
    assert adj_ids.shape == (4 * padded,)
    assert adj_words.shape == (4 * padded, 128)
    assert adj_masks.shape == (padded, 128)
    got = _apply_packed(
        original,
        np.asarray(adj_ids),
        np.asarray(adj_words),
        np.asarray(adj_masks),
        offset=2 * shift,
    )
    ref = _apply_packed(
        original,
        np.asarray(nat_ids),
        np.asarray(nat_words),
        np.asarray(nat_masks),
        offset=2 * shift,
    )
    np.testing.assert_array_equal(got, ref)


def test_write_swa_word_pool_rejects_negative_shift():
    raw = jnp.zeros((256, 128), jnp.int32)
    records = jnp.array([64], jnp.int32)
    values = jnp.zeros((1, 512), jnp.bfloat16)
    with pytest.raises(ValueError, match="non-negative"):
        write_swa_word_pool(raw, records, values, page_size=64, shift=-64)


# ---------------------------------------------------------------------------
# TPU tests: KV publication, SWA word pool (incl. fused pack), chunked pipeline
# ---------------------------------------------------------------------------


@pytest.mark.tpu_test
@pytest.mark.parametrize("banked", [False, True])
def test_publish_csa2_kv_matches_numpy_reference(sparsecore_device, banked):
    """Verify single- and two-bank SparseCore KV publication bit-exactly."""
    rng = np.random.default_rng(43)
    bank0_rows, bank1_rows = 2048, 1024
    total_rows = bank0_rows + bank1_rows if banked else bank0_rows
    orig_words = rng.integers(-(1 << 31), 1 << 31, (total_rows, 128), dtype=np.int32)
    orig_scales = rng.uniform(0.1, 2.0, (total_rows,)).astype(np.float32)

    # Non-multiple of lanes * cores with valid records across both banks,
    # boundary IDs, and negative / out-of-range skips.
    n_records = 73
    boundary_valid = sorted(
        {0, bank0_rows - 1, total_rows - 1, *([bank0_rows] if banked else [])}
    )
    remaining = np.setdiff1d(
        np.arange(total_rows, dtype=np.int32),
        np.asarray(boundary_valid, dtype=np.int32),
    )
    chosen = np.concatenate(
        (
            np.asarray(boundary_valid, dtype=np.int32),
            rng.choice(remaining, size=50 - len(boundary_valid), replace=False).astype(
                np.int32
            ),
        )
    )
    out_of_range = np.array([-5, total_rows, total_rows + 17], dtype=np.int32)
    records = np.full(n_records, -1, dtype=np.int32)
    records[: len(chosen)] = chosen
    records[len(chosen) : len(chosen) + len(out_of_range)] = out_of_range
    rng.shuffle(records)

    src_kv = jnp.asarray(rng.standard_normal((n_records, 512)) * 0.3, jnp.bfloat16)
    enc_words, enc_scales = encode_csa2_kv(src_kv)
    enc_words_np = np.asarray(enc_words)
    enc_scales_np = np.asarray(enc_scales)

    expected_words = orig_words.copy()
    expected_scales = orig_scales.copy()
    for i, rec in enumerate(records):
        if 0 <= rec < total_rows:
            expected_words[rec] = enc_words_np[i]
            expected_scales[rec] = enc_scales_np[i]

    words_in = jax.device_put(orig_words)
    scales_in = jax.device_put(orig_scales)
    if banked:
        words_in = (words_in[:bank0_rows], words_in[bank0_rows:])
        scales_in = (scales_in[:bank0_rows], scales_in[bank0_rows:])

    records_dev = jnp.asarray(records)
    compiled = publish_csa2_kv.lower(
        words_in, scales_in, records_dev, enc_words, enc_scales
    ).compile()
    memory = compiled.memory_analysis()
    pool_bytes = orig_words.nbytes + orig_scales.nbytes
    assert memory.alias_size_in_bytes == pool_bytes
    assert memory.temp_size_in_bytes < pool_bytes
    out_words, out_scales = compiled(
        words_in, scales_in, records_dev, enc_words, enc_scales
    )
    got_words = (
        np.concatenate(jax.device_get(out_words)) if banked else np.asarray(out_words)
    )
    got_scales = (
        np.concatenate(jax.device_get(out_scales)) if banked else np.asarray(out_scales)
    )
    np.testing.assert_array_equal(got_words, expected_words)
    np.testing.assert_array_equal(got_scales, expected_scales)


@pytest.mark.tpu_test
@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("banked", [False, True])
def test_gather_csa2_kv_sc_zeroes_out_of_range_ids(sparsecore_device, banked, deep):
    """Out-of-range record IDs (>= total rows or < 0) zero-fill without OOB DMA."""
    rng = np.random.default_rng(57)
    bank0_rows, bank1_rows = 113, 97
    total_rows = bank0_rows + bank1_rows if banked else bank0_rows
    words_np = rng.integers(-(1 << 31), 1 << 31, (total_rows, 128), dtype=np.int32)
    scales_np = rng.uniform(0.1, 2.0, (total_rows,)).astype(np.float32)

    records_np = rng.integers(0, total_rows, (4, 512), dtype=np.int32)
    records_np[0, :6] = [-5, -1, 0, total_rows - 1, total_rows, total_rows + 17]
    records_np[1, 10:14] = [bank0_rows - 1, bank0_rows, total_rows, 100000]

    words_dev = jax.device_put(words_np)
    scales_dev = jax.device_put(scales_np)
    if banked:
        words_dev = (words_dev[:bank0_rows], words_dev[bank0_rows:])
        scales_dev = (scales_dev[:bank0_rows], scales_dev[bank0_rows:])

    got_words, got_scales = gather_csa2_kv_sc(
        words_dev, scales_dev, jnp.asarray(records_np), deep=deep
    )
    in_bounds = (records_np >= 0) & (records_np < total_rows)
    safe_ids = np.where(in_bounds, records_np, 0)
    expected_words = np.where(in_bounds[..., None], words_np[safe_ids], 0)
    expected_scales = np.where(in_bounds, scales_np[safe_ids], 0.0)
    np.testing.assert_array_equal(np.asarray(got_words), expected_words)
    np.testing.assert_array_equal(np.asarray(got_scales), expected_scales)


@pytest.mark.tpu_test
@pytest.mark.parametrize("adjacent", [False, True])
@pytest.mark.parametrize("shift", [0, 128])
@pytest.mark.parametrize("banked", [False, True])
def test_publish_shared_word_pool(sparsecore_device, banked, shift, adjacent):
    page_size, rows = 64, 16384
    rng = np.random.default_rng(17)
    original = rng.integers(-(1 << 31), 1 << 31, (rows, 128), dtype=np.int32)
    last = rows // 2 - 1 - shift
    records = np.array([-1, 0, 63, 64, 65, 67, 70, rows // 4, last], np.int32)
    values = np.asarray(
        jnp.asarray(rng.standard_normal((len(records), 512)), jnp.bfloat16)
    )
    expected = _expected_swa_word_pool(original, records, values, page_size, shift)
    raw = jax.device_put(original)
    if banked:
        raw = (raw[: rows // 2], raw[rows // 2 :])
    compiled = write_swa_word_pool.lower(
        raw,
        jnp.asarray(records),
        jnp.asarray(values),
        page_size=page_size,
        shift=shift,
        adjacent=adjacent,
    ).compile()
    memory = compiled.memory_analysis()
    assert memory.alias_size_in_bytes == original.nbytes
    assert memory.temp_size_in_bytes < original.nbytes
    updated = compiled(raw, jnp.asarray(records), jnp.asarray(values))
    actual = np.concatenate(jax.device_get(updated)) if banked else np.asarray(updated)
    np.testing.assert_array_equal(actual, expected)
    view = jax.jit(lambda x: swa_word_pages(x, page_size)).lower(updated).compile()
    assert view.memory_analysis().temp_size_in_bytes == 0
    pages = view(updated)
    for bank in pages if banked else (pages,):
        assert bank.shape[1:] == (2 * page_size, 128)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fusion_mode", ["auto", "off"])
@pytest.mark.parametrize("tokens", sorted(prep.SWA_PACK_TOKENS))
def test_publish_word_pool_fused_pack_tpu(
    sparsecore_device, monkeypatch, tokens, fusion_mode
):
    """Exercise write_swa_word_pool's fused pack and static fusion_mode on hardware."""
    if problem := prep.tpu_version_problem():
        pytest.skip(f"Fused swa_pack requires measured TPU version: {problem}")
    page_size, rows = 64, 16384
    rng = np.random.default_rng(tokens + 5)
    original = rng.integers(-(1 << 31), 1 << 31, (rows, 128), dtype=np.int32)
    records = 64 + rng.permutation(tokens).astype(np.int32)
    records[::13] = -1
    records[1::17] = 3  # below null page
    values = np.asarray(jnp.asarray(rng.standard_normal((tokens, 512)), jnp.bfloat16))
    expected = _expected_swa_word_pool(original, records, values, page_size)

    admitted: list[bool] = []
    real_admit = prep.admit

    def spy_admit(*args, **kwargs):
        ok = real_admit(*args, **kwargs)
        if args and args[0] == "swa_pack":
            admitted.append(ok)
        return ok

    monkeypatch.setattr(prep, "admit", spy_admit)
    updated = write_swa_word_pool(
        jax.device_put(original),
        jnp.asarray(records),
        jnp.asarray(values),
        page_size=page_size,
        fusion_mode=fusion_mode,
    )
    assert admitted == [fusion_mode == "auto"]
    np.testing.assert_array_equal(np.asarray(updated), expected)


@pytest.mark.tpu_test
@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("non_causal", [False, True])
def test_chunked_attention_preserves_requests_and_reusable_kv(
    sparsecore_device, banked, non_causal
):
    tokens, heads, chunk_size, page_size = 193, 8, 64, 32
    rng = np.random.default_rng(31)

    def random(shape):
        return jnp.asarray(rng.standard_normal(shape) * 0.2, jnp.bfloat16)

    q = random((tokens, heads, 512))
    words, scales = encode_csa2_kv(random((257, 512)))
    starts = jnp.array([0, 0, 43, 43, 103, 155, 155], jnp.int32)
    positions = jnp.array(
        [*range(160, 203), *range(240, 300), *range(330, 382)] + [0] * 38,
        jnp.int32,
    )
    counts = jnp.array(rng.integers(0, 513, tokens), jnp.int32)
    counts = jnp.where(jnp.arange(tokens) < 155, counts, 0)
    records = jnp.array(rng.integers(0, 257, (tokens, 512)), jnp.int32)
    records = jnp.where(jnp.arange(512) < counts[:, None], records, -1)
    selected = jnp.maximum(records, 0)
    expected_words = jnp.where(records[:, :, None] >= 0, words[selected], 0)
    expected_scales = jnp.where(records >= 0, scales[selected], 0)
    table = jnp.arange(1, 97, dtype=jnp.int32).reshape(6, 16)
    metadata, bounds, _ = prepare_swa_metadata(
        table,
        starts,
        positions,
        jnp.array([0, 150, 0, 200, 300, 0], jnp.int32),
        page_size=page_size,
        page_stride=page_size,
        row_offset=0,
        non_causal=non_causal,
    )
    swa = random((97, page_size, 512)).at[0].set(0)
    word_banks = (words[:113], words[113:]) if banked else words
    scale_banks = (scales[:113], scales[113:]) if banked else scales
    swa_banks = (swa[:48], swa[48:]) if banked else swa
    angles = jnp.asarray(rng.standard_normal((tokens, 64)) * 0.1)
    rope = jnp.stack(
        (
            jnp.concatenate((jnp.ones_like(angles), jnp.cos(angles)), axis=1),
            jnp.concatenate((jnp.zeros_like(angles), jnp.sin(angles)), axis=1),
        ),
        axis=1,
    )
    sink = jnp.linspace(-1, 1, heads, dtype=jnp.float32)
    kwargs = dict(scale=512**-0.5, compress_ratio=2, bq=6)

    def attend(query, selected_words, selected_scales, offset=0):
        end = offset + query.shape[0]
        return csa2(
            query,
            selected_words,
            selected_scales,
            swa_banks,
            jnp.clip(starts - offset, 0, query.shape[0]),
            positions[offset:end],
            sink,
            rope[offset:end],
            swa_metadata=metadata,
            swa_bounds=bounds if non_causal else None,
            main_lengths=counts[offset:end],
            **kwargs,
        )

    order = jnp.argsort(jnp.where(records >= 0, records, jnp.iinfo(jnp.int32).max))
    expected = attend(
        q,
        jnp.take_along_axis(expected_words, order[:, :, None], axis=1),
        jnp.take_along_axis(expected_scales, order, axis=1),
    )

    def pipeline(chunk, deep_gather=False):
        return csa2_pipeline(
            q,
            word_banks,
            scale_banks,
            records,
            swa_banks,
            starts,
            positions,
            sink,
            rope,
            metadata,
            bounds if non_causal else None,
            counts,
            chunk_size=chunk,
            deep_gather=deep_gather,
            **kwargs,
        )

    output, gathered_words, gathered_scales = pipeline(chunk_size)
    single_out, single_words, single_scales = pipeline(tokens)
    for chunk in (48, chunk_size, tokens):
        reference = pipeline(chunk)
        for variant, default in zip(pipeline(chunk, deep_gather=True), reference):
            np.testing.assert_array_equal(variant, default)
    np.testing.assert_array_equal(single_words, gathered_words)
    np.testing.assert_array_equal(single_scales, gathered_scales)
    np.testing.assert_allclose(single_out, output, atol=2e-3, rtol=2e-2)
    np.testing.assert_allclose(output, expected, atol=2e-3, rtol=2e-2)
    np.testing.assert_array_equal(output[155:], 0)
    np.testing.assert_array_equal(gathered_words, expected_words)
    np.testing.assert_array_equal(gathered_scales, expected_scales)

    next_q = q * jnp.bfloat16(0.7)
    reused = attend(next_q, gathered_words, gathered_scales)
    np.testing.assert_allclose(
        reused, attend(next_q, expected_words, expected_scales), atol=2e-3, rtol=2e-2
    )


def _offset_inputs(ragged):
    tokens, heads, page_size = 40, 8, 32
    rng = np.random.default_rng(7)

    def random(shape):
        return jnp.asarray(rng.standard_normal(shape) * 0.2, jnp.bfloat16)

    if ragged:
        starts = jnp.array([0, 15, 15, 40], jnp.int32)
        positions = jnp.array([*range(100, 115), *range(300, 325)], jnp.int32)
    else:
        starts = jnp.array([0, 40], jnp.int32)
        positions = jnp.arange(200, 240, dtype=jnp.int32)
    batch = starts.shape[0] - 1
    words, scales = encode_csa2_kv(random((97, 512)))
    counts = jnp.array(rng.integers(0, 513, tokens), jnp.int32)
    records = jnp.array(rng.integers(0, 97, (tokens, 512)), jnp.int32)
    records = jnp.where(jnp.arange(512) < counts[:, None], records, 0)
    table = jnp.arange(1, 1 + batch * 16, dtype=jnp.int32).reshape(batch, 16)
    metadata, _, _ = prepare_swa_metadata(
        table,
        starts,
        positions,
        jnp.zeros(batch, jnp.int32),
        page_size=page_size,
        page_stride=page_size,
        row_offset=0,
    )
    angles = jnp.asarray(rng.standard_normal((tokens, 64)) * 0.1)
    rope = jnp.stack(
        (
            jnp.concatenate((jnp.ones_like(angles), jnp.cos(angles)), axis=1),
            jnp.concatenate((jnp.zeros_like(angles), jnp.sin(angles)), axis=1),
        ),
        axis=1,
    )
    return dict(
        main_kv=words[records],
        main_kv_scale=scales[records],
        swa_kv=random((1 + batch * 16, page_size, 512)).at[0].set(0),
        starts=starts,
        positions=positions,
        sink=jnp.linspace(-1, 1, heads, dtype=jnp.float32),
        rope_cache=rope,
        swa_metadata=metadata,
        main_lengths=counts,
    ), random


def test_offset_attention_requires_matching_owners():
    inputs, random = _offset_inputs(False)
    q = random((96, 8, 512))
    kv_out = jnp.zeros((96, 512, 128), jnp.int32)
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("core",),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        with pytest.raises(ValueError, match="require out and kv_out"):
            jax.make_jaxpr(lambda q_, d: csa2(q_, **d, query_offset=24))(q, inputs)
        with pytest.raises(ValueError, match="together"):
            jax.make_jaxpr(lambda q_, d: csa2(q_, **d, query_offset=24, out=q_))(
                q, inputs
            )
        with pytest.raises(ValueError, match="excludes"):
            jax.make_jaxpr(
                lambda q_, d, kv_: csa2(
                    q_,
                    **d,
                    query_offset=24,
                    out=q_,
                    kv_out=kv_,
                    new_owners=True,
                )
            )(q, inputs, kv_out)
        with pytest.raises(ValueError, match="within q"):
            jax.make_jaxpr(
                lambda q_, d, kv_: csa2(
                    q_,
                    **d,
                    query_offset=60,
                    out=q_,
                    kv_out=kv_,
                )
            )(q, inputs, kv_out)


@pytest.mark.tpu_test
@pytest.mark.parametrize("ragged", [False, True])
def test_offset_attention_updates_only_its_owner_rows(ragged):
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 attention requires TPU")
    inputs, random = _offset_inputs(ragged)
    tokens, offset = inputs["positions"].shape[0], 24
    q = random((96, 8, 512))
    rows = np.arange(offset, offset + tokens)
    expected = csa2(q[rows], **inputs, bq=8)
    out = random(q.shape)
    kv_out = jnp.asarray(
        np.random.default_rng(3).integers(-(2**31), 2**31, (96, 512, 128)), jnp.int32
    )
    got, got_kv = csa2(q, **inputs, bq=8, query_offset=offset, out=out, kv_out=kv_out)
    others = np.setdiff1d(np.arange(96), rows)
    np.testing.assert_array_equal(got[rows], expected)
    np.testing.assert_array_equal(got[others], out[others])
    np.testing.assert_array_equal(got_kv[rows], inputs["main_kv"])
    np.testing.assert_array_equal(got_kv[others], kv_out[others])


@pytest.mark.tpu_test
def test_new_owner_attention_writes_offset_rows():
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 attention requires TPU")
    inputs, random = _offset_inputs(True)
    tokens, offset = inputs["positions"].shape[0], 24
    q = random((96, 8, 512))
    rows = np.arange(offset, offset + tokens)
    expected = csa2(q[rows], **inputs, bq=8)
    got, got_kv = csa2(q, **inputs, bq=8, query_offset=offset, new_owners=True)
    assert got.shape == q.shape and got_kv.shape == (96, 512, 128)
    np.testing.assert_array_equal(got[rows], expected)
    np.testing.assert_array_equal(got_kv[rows], inputs["main_kv"])


@pytest.mark.tpu_test
def test_chunked_pipeline_writes_owners_without_joins(sparsecore_device):
    tokens, heads = 256, 8
    words, scales = encode_csa2_kv(jnp.zeros((257, 512), jnp.bfloat16))
    table = jnp.arange(1, 17, dtype=jnp.int32).reshape(1, 16)
    starts = jnp.array([0, tokens], jnp.int32)
    positions = jnp.arange(tokens, dtype=jnp.int32)
    metadata, _, _ = prepare_swa_metadata(
        table,
        starts,
        positions,
        jnp.zeros(1, jnp.int32),
        page_size=32,
        page_stride=32,
        row_offset=0,
    )

    def layer(q, records):
        return csa2_pipeline(
            q,
            words,
            scales,
            records,
            jnp.zeros((17, 32, 512), jnp.bfloat16),
            starts,
            positions,
            jnp.zeros(heads, jnp.float32),
            jnp.zeros((tokens, 2, 128), jnp.float32),
            metadata,
            None,
            jnp.full(tokens, 512, jnp.int32),
            chunk_size=64,
            bq=8,
            scale=512**-0.5,
            compress_ratio=2,
        )

    def two_layers(q, records):
        first = layer(q, records)
        second = layer(first[0], records)
        return first, second

    text = (
        jax.jit(two_layers)
        .lower(
            jax.ShapeDtypeStruct((tokens, heads, 512), jnp.bfloat16),
            jax.ShapeDtypeStruct((tokens, 512), jnp.int32),
        )
        .compile()
        .as_text()
    )
    owners = rf"(s32\[{tokens},512,128\]|bf16\[{tokens},{heads},512\])"
    joins = re.findall(
        rf"= {owners}\S* (fusion|concatenate|dynamic-update-slice|copy)\(", text
    )
    assert not joins, joins
