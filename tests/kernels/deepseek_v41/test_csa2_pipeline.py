# SPDX-License-Identifier: Apache-2.0
"""Chunk boundaries preserve ragged requests, SWA visibility and cached KV."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import (
    encode_csa2_kv,
    gather_csa2_kv_sc,
    prepare_swa_metadata,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2
from vllm_torchtpu.kernels.deepseek_v41.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)


@pytest.fixture
def sparsecore_device():
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 pipeline requires a TPU with SparseCore")
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("CSA2 pipeline requires SparseCore")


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
    # The deep gather only changes staging: chunked and
    # single-chunk results, including zeroed invalid rows, must be bitwise
    # equal to the default.
    # Rows past the last request (155) are unspecified in the KV owner.
    for chunk in (chunk_size, tokens):
        reference = pipeline(chunk)
        for i, (variant, default) in enumerate(
            zip(pipeline(chunk, deep_gather=True), reference)
        ):
            rows = slice(0, 155) if i == 1 else slice(None)
            np.testing.assert_array_equal(variant[rows], default[rows])
    np.testing.assert_allclose(output, expected, atol=2e-3, rtol=2e-2)
    np.testing.assert_array_equal(output[155:], 0)
    np.testing.assert_array_equal(gathered_words[:155], expected_words[:155])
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


@pytest.mark.skipif("jax.default_backend() != 'tpu'", reason="CSA2 attention")
def test_offset_attention_zeroes_padding_rows():
    # Rows past starts[B] get no query tile: their attention rows are zeroed,
    # request rows still reach the KV owner.
    inputs, random = _offset_inputs(True)
    inputs["starts"] = jnp.array([0, 15, 15, 31], jnp.int32)
    tokens, offset = inputs["positions"].shape[0], 24
    q = random((96, 8, 512))
    rows = np.arange(offset, offset + tokens)
    expected = csa2(q[rows], **inputs, bq=8)
    out = random(q.shape)
    kv_out = jnp.asarray(
        np.random.default_rng(5).integers(-(2**31), 2**31, (96, 512, 128)), jnp.int32
    )
    got, got_kv = csa2(q, **inputs, bq=8, query_offset=offset, out=out, kv_out=kv_out)
    np.testing.assert_array_equal(got[rows], expected)
    np.testing.assert_array_equal(got[rows[31:]], 0)
    np.testing.assert_array_equal(got_kv[rows[:31]], inputs["main_kv"][:31])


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


@pytest.mark.parametrize("banked", [False, True])
def test_deep_gather_into_owner_rows(sparsecore_device, banked):
    # Gathers into rows [row, row + T) of an owner write exactly what a
    # standalone gather returns there and leave every other row as it was.
    rng = np.random.default_rng(13)
    words, scales = encode_csa2_kv(
        jnp.asarray(rng.standard_normal((4096, 512)) * 0.2, jnp.bfloat16)
    )
    word_banks = (words[:3072], words[3072:]) if banked else words
    scale_banks = (scales[:3072], scales[3072:]) if banked else scales
    records = jnp.asarray(rng.integers(-1, 4096, (2, 128, 512)), jnp.int32)
    owner = (
        jnp.asarray(rng.integers(-(2**31), 2**31, (384, 512, 128)), jnp.int32),
        jnp.asarray(rng.standard_normal((384, 512)), jnp.float32),
    )
    got = owner
    for part, row in zip(records, (0, 256), strict=True):
        got = gather_csa2_kv_sc(
            word_banks, scale_banks, part, deep=True, into=got, row=row
        )
    for part, row in zip(records, (0, 256), strict=True):
        expected = gather_csa2_kv_sc(word_banks, scale_banks, part, deep=True)
        for value, want in zip(got, expected, strict=True):
            np.testing.assert_array_equal(value[row : row + 128], want)
    for value, before in zip(got, owner, strict=True):
        np.testing.assert_array_equal(value[128:256], before[128:256])


@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize("rows", [16, 144, 1024])
def test_deep_gather_rows_alike_match_take(sparsecore_device, banked, rows):
    # Each subcore gathers a contiguous run of rows, each row from its own
    # starting step: rows that share records (as neighbouring prefill rows
    # do), repeated ids and invalid ids must still land at their own slots.
    rng = np.random.default_rng(17)
    words, scales = encode_csa2_kv(
        jnp.asarray(rng.standard_normal((4096, 512)) * 0.2, jnp.bfloat16)
    )
    word_banks = (words[:3072], words[3072:]) if banked else words
    scale_banks = (scales[:3072], scales[3072:]) if banked else scales
    shared = rng.integers(0, 4096, 512)
    own = rng.integers(-1, 4096, (rows, 512))
    records = np.where(rng.random((rows, 512)) < 0.8, shared, own)
    records[rows // 2] = shared
    records = jnp.asarray(records, jnp.int32)
    got = gather_csa2_kv_sc(word_banks, scale_banks, records, deep=True)
    safe = jnp.maximum(records, 0)
    np.testing.assert_array_equal(
        got[0], jnp.where(records[..., None] >= 0, words[safe], 0)
    )
    np.testing.assert_array_equal(got[1], jnp.where(records >= 0, scales[safe], 0))


@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize(("rows", "live"), [(16, 6), (64, 13), (144, 100), (1024, 366)])
def test_deep_gather_padding_rows_are_zero(sparsecore_device, banked, rows, live):
    # Bucket padding rows (all ids invalid) skip their reads and are written
    # as zero rows, also over an owner's old rows; live rows, including their
    # own invalid ids, still match the take.
    rng = np.random.default_rng(19)
    words, scales = encode_csa2_kv(
        jnp.asarray(rng.standard_normal((4096, 512)) * 0.2, jnp.bfloat16)
    )
    word_banks = (words[:3072], words[3072:]) if banked else words
    scale_banks = (scales[:3072], scales[3072:]) if banked else scales
    records = rng.integers(-1, 4096, (rows, 512))
    records[live:] = -1
    records = jnp.asarray(records, jnp.int32)
    safe = jnp.maximum(records, 0)
    want = (
        jnp.where(records[..., None] >= 0, words[safe], 0),
        jnp.where(records >= 0, scales[safe], 0),
    )
    got = gather_csa2_kv_sc(word_banks, scale_banks, records, deep=True)
    for value, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(value, expected)
    owner = (
        jnp.asarray(rng.integers(-(2**31), 2**31, (rows, 512, 128), dtype=np.int32)),
        jnp.asarray(rng.standard_normal((rows, 512)), jnp.float32),
    )
    got = gather_csa2_kv_sc(word_banks, scale_banks, records, deep=True, into=owner)
    for value, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(value, expected)


@pytest.mark.parametrize("banked", [False, True])
@pytest.mark.parametrize(
    ("rows", "live"), [(16, 0), (16, 1), (16, 6), (16, 16), (32, 13), (64, 48)]
)
def test_decode_gather_writes_live_rows(sparsecore_device, banked, rows, live):
    # A decode bucket told its live rows spreads them over every subcore and
    # skips the padding rows after them; live rows match the take, including
    # their invalid ids and a live row with no valid id, which stay zero.
    rng = np.random.default_rng(23)
    words, scales = encode_csa2_kv(
        jnp.asarray(rng.standard_normal((4096, 512)) * 0.2, jnp.bfloat16)
    )
    word_banks = (words[:3072], words[3072:]) if banked else words
    scale_banks = (scales[:3072], scales[3072:]) if banked else scales
    shared = np.sort(rng.integers(0, 4096, 512))
    records = np.where(
        rng.random((rows, 512)) < 0.9, shared, rng.integers(0, 4096, 512)
    )
    records = np.sort(records, axis=1)
    records[:, 400:] = np.where(rng.random((rows, 112)) < 0.5, -1, records[:, 400:])
    if live > 1:
        records[1] = -1
    records[live:] = -1
    records = jnp.asarray(records, jnp.int32)
    safe = jnp.maximum(records, 0)
    got = gather_csa2_kv_sc(
        word_banks,
        scale_banks,
        records,
        deep=True,
        starts=jnp.array([0, live], jnp.int32),
    )
    np.testing.assert_array_equal(
        got[0][:live], jnp.where(records[..., None] >= 0, words[safe], 0)[:live]
    )
    np.testing.assert_array_equal(
        got[1][:live], jnp.where(records >= 0, scales[safe], 0)[:live]
    )


@pytest.mark.parametrize(
    ("tokens", "starts"),
    [
        (16, [0, 6, 6]),
        (32, [0, 6, 12, 24]),
        # Shifted last tile: rows 10-15 attended, 14-15 padding.
        (16, [0, 7, 14]),
        # One request: fixed tiles cover every row, padding included.
        (48, [0, 6]),
    ],
)
def test_decode_pipeline_ignores_unwritten_padding_rows(
    sparsecore_device, tokens, starts
):
    # The deep gather leaves a decode bucket's padding rows unwritten; csa2
    # reads them only into rows it masks out, so attention matches the
    # gather that zeroes them.
    heads, page_size = 8, 32
    rng = np.random.default_rng(29)

    def random(shape):
        return jnp.asarray(rng.standard_normal(shape) * 0.2, jnp.bfloat16)

    starts = jnp.array(starts, jnp.int32)
    live = int(starts[-1])
    q = random((tokens, heads, 512))
    words, scales = encode_csa2_kv(random((4096, 512)))
    word_banks, scale_banks = (
        (words[:3072], words[3072:]),
        (scales[:3072], scales[3072:]),
    )
    positions = jnp.where(
        jnp.arange(tokens) < live, 2000 + jnp.arange(tokens), 0
    ).astype(jnp.int32)
    counts = jnp.where(jnp.arange(tokens) < live, 512, 0).astype(jnp.int32)
    records = jnp.where(
        counts[:, None] > 0,
        jnp.sort(jnp.asarray(rng.integers(0, 4096, (tokens, 512)), jnp.int32), axis=1),
        -1,
    )
    requests = starts.shape[0] - 1
    table = jnp.arange(1, 1 + requests * 80, dtype=jnp.int32).reshape(requests, 80)
    metadata, bounds, _ = prepare_swa_metadata(
        table,
        starts,
        positions,
        jnp.zeros(requests, jnp.int32),
        page_size=page_size,
        page_stride=page_size,
        row_offset=0,
    )
    swa = random((1 + requests * 80, page_size, 512)).at[0].set(0)
    angles = jnp.asarray(rng.standard_normal((tokens, 64)) * 0.1)
    rope = jnp.stack(
        (
            jnp.concatenate((jnp.ones_like(angles), jnp.cos(angles)), axis=1),
            jnp.concatenate((jnp.zeros_like(angles), jnp.sin(angles)), axis=1),
        ),
        axis=1,
    )
    sink = jnp.linspace(-1, 1, heads, dtype=jnp.float32)

    def pipeline(deep_gather):
        return csa2_pipeline(
            q,
            word_banks,
            scale_banks,
            records,
            swa,
            starts,
            positions,
            sink,
            rope,
            metadata,
            None,
            counts,
            chunk_size=tokens,
            deep_gather=deep_gather,
            scale=512**-0.5,
            compress_ratio=2,
            bq=6,
        )

    got, want = pipeline(True), pipeline(False)
    np.testing.assert_array_equal(got[0], want[0])
    for value, expected in zip(got[1:], want[1:], strict=True):
        np.testing.assert_array_equal(value[:live], expected[:live])
