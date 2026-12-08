# SPDX-License-Identifier: Apache-2.0
"""Parity of the TPU v7x CSA2 kernels in v8_kernels against csa2 / csa2_pipeline."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.deepseek_v41.csa2 import v8_kernels
from vllm_torchtpu.kernels.deepseek_v41.csa2.cache import (
    encode_csa2_kv,
    prepare_main_records,
    prepare_swa_metadata,
)
from vllm_torchtpu.kernels.deepseek_v41.csa2.csa2 import csa2
from vllm_torchtpu.kernels.deepseek_v41.csa2.pipeline import (
    csa2_gather_chunk_size,
    csa2_pipeline,
)

HEADS = 64
PAGE = 64
RATIO = 2
SCALE = 512**-0.5
MAX_POSITION = 8192


@pytest.fixture
def tpu():
    if jax.default_backend() != "tpu":
        pytest.skip("CSA2 v8 kernels require a TPU")


@pytest.fixture
def sparsecore_device(tpu):
    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("CSA2 v8 gather requires SparseCore")


def _pack_swa_words(pages):
    """bf16 [P, 64, 512] -> int32 [P, 128, 128] word pool (low half = even token)."""
    bits = jax.lax.bitcast_convert_type(pages, jnp.uint16).astype(jnp.uint32)
    count = pages.shape[0]
    pairs = bits.reshape(count, 32, 2, 512)
    words = pairs[:, :, 0] | (pairs[:, :, 1] << 16)
    return jax.lax.bitcast_convert_type(words, jnp.int32).reshape(count, 128, 128)


def _inverse_rope(cos_sin, positions):
    """The [T, 2, 128] inverse-rotation table csa2 consumes."""
    table = cos_sin[positions]
    tokens = positions.shape[0]
    cos = jnp.concatenate(
        (jnp.ones((tokens, 64)), jnp.repeat(table[:, :32], 2, axis=1)), axis=1
    )
    sin = jnp.repeat(table[:, 32:], 2, axis=1)
    sin *= jnp.where(jnp.arange(64) % 2 == 0, 1.0, -1.0)
    sin = jnp.concatenate((jnp.zeros((tokens, 64)), sin), axis=1)
    return jnp.stack((cos, sin), axis=1)


def _make_case(tokens, lengths, context, seed):
    """Ragged requests of ``lengths`` tokens (token padding up to ``tokens``).

    Physical page 0 of the main pool is dirty (all FP8-NaN bytes) and never
    referenced by a valid selection; the SWA pool's page 0 is zero.
    """
    rng = np.random.default_rng(seed)
    requests = len(lengths)
    starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    live = int(starts[-1])
    positions = np.zeros((tokens,), np.int32)
    for r, length in enumerate(lengths):
        positions[starts[r] : starts[r + 1]] = context[r] + np.arange(length)

    limit = (positions + 1) // RATIO
    limit[live:] = 0
    main_columns = int(limit.max()) // PAGE + 1
    main_pages = np.arange(1, 1 + requests * main_columns, dtype=np.int32)
    main_pages = rng.permutation(main_pages).reshape(requests, main_columns)
    records = (1 + requests * main_columns) * PAGE
    latent = jnp.asarray(rng.standard_normal((records, 512)) * 0.3, jnp.bfloat16)
    words, scales = encode_csa2_kv(latent)
    words = words.at[0].set(-1)

    selected = np.full((tokens, 512), -1, np.int32)
    for t in range(live):
        count = int(rng.integers(0, min(int(limit[t]), 512) + 1))
        if count:
            selected[t, :count] = rng.choice(int(limit[t]), count, replace=False)

    columns = (int(positions.max()) + 64) // PAGE + 2
    table = rng.permutation(np.arange(1, 1 + requests * columns, dtype=np.int32))
    table = table.reshape(requests, columns)
    swa = jnp.asarray(
        rng.standard_normal((1 + requests * columns, PAGE, 512)) * 0.3, jnp.bfloat16
    ).at[0].set(0)
    starts_j = jnp.asarray(starts)
    positions_j = jnp.asarray(positions)
    metadata, _, _ = prepare_swa_metadata(
        jnp.asarray(table),
        starts_j,
        positions_j,
        jnp.zeros((requests,), jnp.int32),
        page_size=PAGE,
        page_stride=PAGE,
        row_offset=0,
    )
    angles = jnp.asarray(rng.standard_normal((MAX_POSITION, 32)) * 0.1, jnp.float32)
    return dict(
        q=jnp.asarray(rng.standard_normal((tokens, HEADS, 512)) * 0.2, jnp.bfloat16),
        words=words,
        scales=scales,
        selected=jnp.asarray(selected),
        main_pages=jnp.asarray(main_pages),
        starts=starts_j,
        positions=positions_j,
        swa=swa,
        metadata=metadata,
        sink=jnp.linspace(-1, 1, HEADS, dtype=jnp.float32),
        cos_sin=jnp.concatenate((jnp.cos(angles), jnp.sin(angles)), axis=1),
    )


CASES = {
    "verify-288": (288, [6] * 48, [300 + 37 * r % 97 for r in range(48)]),
    "prefill-2048": (2048, [2048], [3000]),
    "packed-2048": (2048, [700, 1, 500, 800, 47], [900, 5000, 130, 2000, 77]),
    "padded-decode-2048": (2048, [1] * 48, [200 + 61 * r % 311 for r in range(48)]),
}


def _close(actual, expected):
    actual = np.asarray(actual, np.float32)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, np.asarray(expected, np.float32), 3e-3, 3e-2)


@pytest.mark.parametrize("name", list(CASES))
def test_gather_for_csa2_matches_prepare_main_records(sparsecore_device, name):
    tokens, lengths, context = CASES[name]
    case = _make_case(tokens, lengths, context, seed=7)
    records, expected_counts = prepare_main_records(
        case["selected"], case["main_pages"], case["starts"], page_size=PAGE
    )
    valid = records >= 0
    safe = jnp.maximum(records, 0)
    words, scales, counts = v8_kernels.gather_csa2_kv_v8_for_csa2(
        case["words"],
        case["scales"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    assert words.shape == (tokens, 512, 128) and words.dtype == jnp.int32
    assert scales.shape == (tokens, 512) and scales.dtype == jnp.float32
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(
        scales, jnp.where(valid, case["scales"][safe], jnp.float32(0))
    )
    np.testing.assert_array_equal(
        jnp.where(valid[:, :, None], words, 0),
        jnp.where(valid[:, :, None], case["words"][safe], 0),
    )


@pytest.mark.parametrize("name", list(CASES))
def test_gather_then_csa2_matches_pipeline(sparsecore_device, name):
    tokens, lengths, context = CASES[name]
    case = _make_case(tokens, lengths, context, seed=11)
    bq = 6 if tokens <= 384 else 16
    rope = _inverse_rope(case["cos_sin"], case["positions"])
    records, counts = prepare_main_records(
        case["selected"], case["main_pages"], case["starts"], page_size=PAGE
    )
    expected, _, _ = csa2_pipeline(
        case["q"],
        case["words"],
        case["scales"],
        records,
        case["swa"],
        case["starts"],
        case["positions"],
        case["sink"],
        rope,
        case["metadata"],
        None,
        counts,
        chunk_size=csa2_gather_chunk_size(tokens),
        bq=bq,
        scale=SCALE,
        compress_ratio=RATIO,
    )
    words, scales, v8_counts = v8_kernels.gather_csa2_kv_v8_for_csa2(
        case["words"],
        case["scales"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    for swa in (case["swa"], _pack_swa_words(case["swa"])):
        actual = csa2(
            case["q"],
            words,
            scales,
            swa,
            case["starts"],
            case["positions"],
            case["sink"],
            rope,
            swa_metadata=case["metadata"],
            main_lengths=v8_counts,
            compress_ratio=RATIO,
            scale=SCALE,
            bq=bq,
        )
        _close(actual, expected)


def _check_physical_records_gather():
    """compress_ratio=None keeps prepare_main_records' contract for physical record IDs."""
    tokens, live, page_records = 64, 48, 256
    rng = np.random.default_rng(11)
    positions = np.zeros((tokens,), np.int32)
    positions[:live] = np.arange(live)
    limit = (positions + 1) // RATIO
    selected = np.full((tokens, 512), -1, np.int32)
    exceeds = False
    for t in range(tokens):
        count = int(rng.integers(1, 200))
        selected[t, :count] = rng.choice(page_records, count, replace=False)
        exceeds |= bool((selected[t, :count] >= max(int(limit[t]), 1)).any())
    assert exceeds, "case must contain record IDs beyond (pos + 1) // ratio"
    latent = jnp.asarray(rng.standard_normal((page_records, 512)) * 0.3, jnp.bfloat16)
    words, scales = encode_csa2_kv(latent)
    main_pages = jnp.zeros((1, 1), jnp.int32)
    starts = jnp.asarray([0, live], jnp.int32)
    selected = jnp.asarray(selected)
    records, expected_counts = prepare_main_records(
        selected, main_pages, starts, page_size=page_records
    )
    valid = records >= 0
    safe = jnp.maximum(records, 0)
    got_words, got_scales, counts = v8_kernels.gather_csa2_kv_v8_for_csa2(
        words,
        scales,
        selected,
        main_pages,
        page_records,
        starts,
        jnp.asarray(positions),
        compress_ratio=None,
    )
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(
        got_scales, jnp.where(valid, scales[safe], jnp.float32(0))
    )
    np.testing.assert_array_equal(
        jnp.where(valid[:, :, None], got_words, 0),
        jnp.where(valid[:, :, None], words[safe], 0),
    )


def test_gather_for_csa2_physical_records_match_prepare_main_records(sparsecore_device):
    _check_physical_records_gather()


def test_gather_for_csa2_1m_context_page_table(sparsecore_device):
    """1M-context Decode: a (48, 2048) page table (98,304 entries, 384 KiB) over a small physical pool."""
    tokens, requests, page_records, columns, pool_pages = 288, 48, 256, 2048, 512
    rng = np.random.default_rng(23)
    lengths = [6] * requests
    starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    positions = np.zeros((tokens,), np.int32)
    for r in range(requests):
        first = 1_000_000 + 37 * r
        positions[starts[r] : starts[r + 1]] = first + np.arange(lengths[r])
    limit = (positions + 1) // RATIO
    main_pages = rng.integers(1, pool_pages, size=(requests, columns)).astype(np.int32)
    selected = np.full((tokens, 512), -1, np.int32)
    for t in range(tokens):
        count = int(rng.integers(1, 513))
        selected[t, :count] = rng.choice(int(limit[t]), count, replace=False)
    latent = jnp.asarray(
        rng.standard_normal((pool_pages * page_records, 512)) * 0.3, jnp.bfloat16
    )
    words, scales = encode_csa2_kv(latent)
    words = words.at[0].set(-1)
    selected, main_pages = jnp.asarray(selected), jnp.asarray(main_pages)
    starts, positions = jnp.asarray(starts), jnp.asarray(positions)
    assert main_pages.shape == (48, 2048) and words.shape == (512 * 256, 128)
    assert v8_kernels.can_use_sc_gather_v8(selected, main_pages, page_records)

    records, expected_counts = prepare_main_records(
        selected, main_pages, starts, page_size=page_records
    )
    valid = records >= 0
    safe = jnp.maximum(records, 0)
    got_words, got_scales, counts = v8_kernels.gather_csa2_kv_v8_for_csa2(
        words,
        scales,
        selected,
        main_pages,
        page_records,
        starts,
        positions,
        compress_ratio=None,
    )
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(
        got_scales, jnp.where(valid, scales[safe], jnp.float32(0))
    )
    np.testing.assert_array_equal(
        jnp.where(valid[:, :, None], got_words, 0),
        jnp.where(valid[:, :, None], words[safe], 0),
    )


@pytest.mark.cpu_test
def test_cpu_gather_for_csa2_physical_records():
    if jax.default_backend() == "tpu":
        pytest.skip("CPU fallback check")
    _check_physical_records_gather()


@pytest.mark.parametrize("words_pool", [False, True], ids=["bf16-swa", "int32-swa"])
@pytest.mark.parametrize("mode", ["sentinel", "main_lengths"])
def test_decode1_matches_csa2(sparsecore_device, mode, words_pool):
    case = _make_case(48, [1] * 48, [200 + 61 * r % 311 for r in range(48)], seed=13)
    swa = _pack_swa_words(case["swa"]) if words_pool else case["swa"]
    assert v8_kernels.can_use_decode1_v8(case["q"], swa, case["metadata"])
    gather_args = (
        case["words"],
        case["scales"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    words, scales_rows128 = v8_kernels.gather_csa2_kv_v8(*gather_args)
    assert scales_rows128.shape == (48 * 4, 128)
    scales_2d = scales_rows128.reshape(48, 512)
    counts = jnp.sum(scales_2d >= 0.0, axis=1, dtype=jnp.int32)
    clean = jnp.maximum(scales_2d, 0.0)
    expected = csa2(
        case["q"],
        words,
        clean,
        swa,
        case["starts"],
        case["positions"],
        case["sink"],
        _inverse_rope(case["cos_sin"], case["positions"]),
        swa_metadata=case["metadata"],
        main_lengths=counts,
        compress_ratio=RATIO,
        scale=SCALE,
        bq=6,
    )
    if mode == "sentinel":
        marked = scales_rows128
        lengths = None
    else:
        marked = clean
        lengths = counts
    actual = v8_kernels.attend_decode1_v8(
        case["q"],
        words,
        marked,
        swa,
        case["metadata"],
        case["starts"],
        case["positions"],
        case["sink"],
        case["cos_sin"],
        SCALE,
        main_lengths=lengths,
    )
    _close(actual, expected)


@pytest.mark.parametrize("words_pool", [False, True], ids=["bf16-swa", "int32-swa"])
@pytest.mark.parametrize(
    "tokens,lengths,context",
    [
        (288, [6] * 48, [300 + 37 * r % 97 for r in range(48)]),
        (2048, [2048], [3000]),
        (48, [1] * 48, [200 + 61 * r % 311 for r in range(48)]),
        (2048, [700, 1, 500, 800, 47], [900, 5000, 130, 2000, 77]),
    ],
    ids=["T288-B48", "T2048-B1", "T48-B48-bq1", "T2048-B5-ragged-bq8"],
)
def test_swa_matches_csa2(tpu, tokens, lengths, context, words_pool):
    case = _make_case(tokens, lengths, context, seed=17)
    swa = _pack_swa_words(case["swa"]) if words_pool else case["swa"]
    assert v8_kernels.can_use_swa_v8(case["q"], swa, case["metadata"])
    expected = csa2(
        case["q"],
        None,
        None,
        swa,
        case["starts"],
        case["positions"],
        case["sink"],
        _inverse_rope(case["cos_sin"], case["positions"]),
        swa_metadata=case["metadata"],
        scale=SCALE,
        bq=6 if tokens <= 384 else 16,
    )
    actual = v8_kernels.attend_swa_v8(
        case["q"],
        swa,
        case["metadata"],
        case["starts"],
        case["positions"],
        case["sink"],
        case["cos_sin"],
        SCALE,
    )
    _close(actual, expected)


def test_gather_cos_sin_colmajor_matches_row_gather(tpu):
    rng = np.random.default_rng(3)
    table = jnp.asarray(rng.standard_normal((MAX_POSITION, 64)), jnp.float32)
    # Contiguous runs, a run crossing a 128-row block, repeats and padding zeros.
    positions = np.concatenate(
        [
            np.arange(500, 520),
            np.arange(120, 140),
            rng.integers(0, MAX_POSITION, 37),
            np.full(9, 777),
            np.zeros(14),
        ]
    ).astype(np.int32)
    actual = v8_kernels.gather_cos_sin_colmajor(table, jnp.asarray(positions))
    assert actual.shape == (positions.shape[0], 64) and actual.dtype == jnp.float32
    np.testing.assert_array_equal(actual, table[positions])


@pytest.mark.cpu_test
def test_cpu_gather_cos_sin_and_predicates():
    if jax.default_backend() == "tpu":
        pytest.skip("CPU fallback check")
    table = jnp.arange(256 * 64, dtype=jnp.float32).reshape(256, 64)
    positions = jnp.array([5, 5, 200, 0], jnp.int32)
    np.testing.assert_array_equal(
        v8_kernels.gather_cos_sin_colmajor(table, positions), table[positions]
    )
    selected = jnp.zeros((4, 512), jnp.int32)
    assert not v8_kernels.can_use_sc_gather_v8(selected, jnp.zeros((1, 4), jnp.int32), 64)
    q = jnp.zeros((48, 64, 512), jnp.bfloat16)
    swa = jnp.zeros((2, 64, 512), jnp.bfloat16)
    meta = jnp.zeros((48, 4), jnp.int32)
    assert not v8_kernels.can_use_decode1_v8(q, swa, meta)
    assert not v8_kernels.can_use_swa_v8(q, swa, meta)


@pytest.mark.cpu_test
def test_cpu_gather_matches_reference_selection():
    """The XLA fallback of gather_csa2_kv_v8 follows the validity rule and sentinel."""
    if jax.default_backend() == "tpu":
        pytest.skip("CPU fallback check")
    case = _make_case(288, [6] * 48, [300 + 37 * r % 97 for r in range(48)], seed=5)
    records, counts = prepare_main_records(
        case["selected"], case["main_pages"], case["starts"], page_size=PAGE
    )
    words, scales, got = v8_kernels.gather_csa2_kv_v8_for_csa2(
        case["words"],
        case["scales"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    valid = records >= 0
    np.testing.assert_array_equal(got, counts)
    np.testing.assert_array_equal(
        scales, jnp.where(valid, case["scales"][jnp.maximum(records, 0)], 0)
    )
    np.testing.assert_array_equal(
        jnp.where(valid[:, :, None], words, 0),
        jnp.where(valid[:, :, None], case["words"][jnp.maximum(records, 0)], 0),
    )
