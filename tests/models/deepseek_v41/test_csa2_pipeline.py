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
"""Chunk boundaries preserve ragged requests, SWA visibility and cached KV."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.deepseek_v41.kernels.csa2.cache import (
    _requests,
    encode_csa2_kv,
    prepare_main_records,
    prepare_swa_metadata,
    publish_csa2_kv,
)
from vllm_torchtpu.models.deepseek_v41.kernels.csa2.csa2 import csa2
from vllm_torchtpu.models.deepseek_v41.kernels.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)


@pytest.fixture
def sparsecore_device():
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 pipeline requires a TPU with SparseCore")
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("CSA2 pipeline requires SparseCore")


@pytest.mark.tpu_test
@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("non_causal", [False, True])
def test_chunked_attention_preserves_requests_and_reusable_kv(
    sparsecore_device, banked, non_causal
):
    # Three requests straddle chunk boundaries, with empty requests interleaved
    # and a final chunk containing only padding. Noncausal windows include KV
    # beyond the end of the current chunk.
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

    # The selector may return any order within the valid prefix. Compare the
    # unsorted gather pipeline with attention over the same sorted KV records.
    order = jnp.argsort(jnp.where(records >= 0, records, jnp.iinfo(jnp.int32).max))
    expected = attend(
        q,
        jnp.take_along_axis(expected_words, order[:, :, None], axis=1),
        jnp.take_along_axis(expected_scales, order, axis=1),
    )

    def pipeline(chunk):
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
            **kwargs,
        )

    # Chunked and single-chunk runs, zeroed invalid rows included.
    for chunk in (tokens, chunk_size):
        output, gathered_words, gathered_scales = pipeline(chunk)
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


@pytest.mark.tpu_test
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="CSA2 attention")
def test_offset_attention_updates_only_its_owner_rows(ragged):
    # A chunk call writes attention and staged KV to rows [offset, offset + T)
    # of the aliased owners; every other owner row keeps its contents.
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


def test_offset_attention_requires_matching_owners():
    inputs, random = _offset_inputs(False)
    q = random((96, 8, 512))
    with pytest.raises(ValueError, match="require out and kv_out"):
        csa2(q, **inputs, query_offset=24)
    with pytest.raises(ValueError, match="together"):
        csa2(q, **inputs, query_offset=24, out=q)
    with pytest.raises(ValueError, match="excludes"):
        csa2(
            q,
            **inputs,
            query_offset=24,
            out=q,
            kv_out=jnp.zeros((96, 512, 128), jnp.int32),
            new_owners=True,
        )
    with pytest.raises(ValueError, match="within q"):
        csa2(
            q,
            **inputs,
            query_offset=60,
            out=q,
            kv_out=jnp.zeros((96, 512, 128), jnp.int32),
        )


@pytest.mark.tpu_test
def test_new_owner_attention_writes_offset_rows():
    # The first chunk allocates both owners; only its rows are defined.
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 attention")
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
    # Chunked attention writes its output and gathered KV in place: no
    # whole-T update, concatenation or copy of either owner remains, also
    # when several layers' pipelines share one program.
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
        # Identical uninitialized owners would be merged across layers and
        # one layer's owners copied, so each layer must allocate its own.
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


def test_gather_chunk_size_splits_only_measured_small_buckets():
    # The 288-query decode bucket was measured faster in 96-row chunks; other
    # buckets up to 512 queries stay one chunk, larger ones use 128 rows.
    assert csa2_gather_chunk_size(288) == 96
    for tokens in (1, 6, 128, 144, 287, 289, 512):
        assert csa2_gather_chunk_size(tokens) == tokens
    for tokens in (513, 2048, 8192):
        assert csa2_gather_chunk_size(tokens) == 128


def _starts(rng, requests, tokens, first=0):
    counts = rng.integers(0, 2 * tokens // requests + 2, requests)
    counts[rng.random(requests) < 0.2] = 0
    starts = np.concatenate(([first], first + np.cumsum(counts)))
    return np.minimum(starts, first + tokens)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("first", [0, 3])
@pytest.mark.parametrize("requests,tokens", [(48, 288), (48, 96), (2, 9)])
def test_csa2_requests_match(seed, first, requests, tokens):
    starts = jnp.asarray(_starts(np.random.default_rng(seed), requests, tokens, first))
    ref = _requests(starts, tokens, onehot=False)
    new = _requests(starts, tokens, onehot=True)
    assert ref.dtype == new.dtype
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(new))


@pytest.mark.tpu_test
@pytest.mark.parametrize("banks", [1, 2])
def test_publish_writes_only_valid_records(sparsecore_device, banks):
    rng = np.random.default_rng(banks)
    total, count, split = 1024, 300, 400
    pool = rng.integers(-(2**31), 2**31 - 1, (total, 128)).astype(np.int32)
    pool_scales = rng.random(total, dtype=np.float32)
    records = rng.permutation(total)[:count].astype(np.int32)
    records[::7] = -1
    values = rng.integers(-(2**31), 2**31 - 1, (count, 128)).astype(np.int32)
    value_scales = rng.random(count, dtype=np.float32)
    expected, expected_scales = pool.copy(), pool_scales.copy()
    valid = records >= 0
    expected[records[valid]] = values[valid]
    expected_scales[records[valid]] = value_scales[valid]

    def owners(array):
        if banks == 1:
            return jnp.asarray(array)
        return jnp.asarray(array[:split]), jnp.asarray(array[split:])

    words, scales = publish_csa2_kv(
        owners(pool),
        owners(pool_scales),
        jnp.asarray(records),
        jnp.asarray(values),
        jnp.asarray(value_scales),
    )
    np.testing.assert_array_equal(_pool(words), expected)
    np.testing.assert_array_equal(_pool(scales), expected_scales)


def _pool(owner):
    return np.concatenate(owner) if isinstance(owner, tuple) else np.asarray(owner)


@pytest.mark.tpu_test
@pytest.mark.parametrize("requests", [32, 48])
def test_fused_main_records_equal_the_native_path(requests):
    """The admitted decode region against the page-id gather it replaces."""
    from unittest import mock

    from vllm_torchtpu.models.deepseek_v41.kernels import decode_preparation as prep

    if jax.default_backend() != "tpu":
        pytest.skip("The fused region and the page-id gather require TPU")
    rng = np.random.default_rng(requests)
    tokens, page_size, columns = 288, 128, 64
    lengths = rng.integers(0, 2 * tokens // requests, requests)
    while lengths.sum() > tokens - 5:
        lengths[np.argmax(lengths)] -= 1
    starts = np.r_[0, np.cumsum(lengths)].astype(np.int32)
    counts = rng.integers(0, 513, tokens)
    selected = rng.integers(0, page_size * columns, (tokens, 512)).astype(np.int32)
    selected[np.arange(512)[None, :] >= counts[:, None]] = -1
    pages = rng.integers(0, 4000, (requests, columns)).astype(np.int32)
    args = (jnp.asarray(selected), jnp.asarray(pages), jnp.asarray(starts))
    assert prep.admit(
        "main_records", tokens=(tokens, requests), buckets=prep.MAIN_RECORD_BATCHES
    )
    fused = prepare_main_records(*args, page_size=page_size)
    with mock.patch.object(prep, "admit", return_value=False):
        native = jax.jit(
            lambda *a: prepare_main_records.__wrapped__(*a, page_size=page_size)
        )(*args)
    for got, want in zip(fused, native, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
