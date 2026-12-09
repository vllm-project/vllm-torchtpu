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


def _split_main_banks(words, scales, main_pages, page_records, fraction=0.45):
    """Split a main pool into two unequal banks, each with a dirty record 0.

    Bank 0 is the first ``fraction`` of the pages with record 0 made dirty (words all
    ones, NaN scale). Bank 1 starts with one extra dirty page (words all ones, NaN
    scales) followed by the remaining pages. The pages after the split move up by one in
    the combined numbering, so ``main_pages`` is remapped and the dirty page is never
    referenced. Returns a dict with the two-bank tuples, the equivalent single-bank
    arrays and the remapped page table.
    """
    pages = words.shape[0] // page_records
    split = min(max(int(pages * fraction), 2), pages - 1)
    cut = split * page_records
    words_lo = words[:cut].at[0].set(-1)
    scales_lo = scales[:cut].at[0].set(jnp.nan)
    words_hi = jnp.concatenate(
        (jnp.full((page_records, 128), -1, jnp.int32), words[cut:])
    )
    scales_hi = jnp.concatenate(
        (jnp.full((page_records,), jnp.nan, jnp.float32), scales[cut:])
    )
    assert words_lo.shape[0] != words_hi.shape[0]
    return dict(
        words_banks=(words_lo, words_hi),
        scales_banks=(scales_lo, scales_hi),
        words=jnp.concatenate((words_lo, words_hi)),
        scales=jnp.concatenate((scales_lo, scales_hi)),
        main_pages=jnp.where(main_pages >= split, main_pages + 1, main_pages),
        split_pages=split,
    )


def _split_swa(swa, fraction=0.45):
    """Two unequal SWA banks; global page ids index their concatenation."""
    split = min(max(int(swa.shape[0] * fraction), 1), swa.shape[0] - 1)
    return swa[:split], swa[split:]


def _two_bank_case(case, fraction=0.45):
    """``_make_case`` output plus two-bank main and SWA pools; the single-bank entries
    are the reference.
    """
    main = _split_main_banks(
        case["words"], case["scales"], case["main_pages"], PAGE, fraction
    )
    out = dict(case)
    out.update(
        words_banks=main["words_banks"],
        scales_banks=main["scales_banks"],
        words=main["words"],
        scales=main["scales"],
        main_pages=main["main_pages"],
        split_pages=main["split_pages"],
        swa_banks=_split_swa(case["swa"], fraction),
        swa_word_banks=_split_swa(_pack_swa_words(case["swa"]), fraction),
    )
    return out


def _assert_two_bank_gather(
    words_banks,
    scales_banks,
    words,
    scales,
    selected,
    main_pages,
    page_records,
    starts,
    positions,
    ratio,
):
    """The two-bank gather equals the prepare_main_records reference over the combined
    single-bank pool.
    """
    records, expected_counts = prepare_main_records(
        selected, main_pages, starts, page_size=page_records
    )
    valid = records >= 0
    safe = jnp.maximum(records, 0)
    got_words, got_scales, counts = v8_kernels.gather_csa2_kv_v8_for_csa2(
        words_banks,
        scales_banks,
        selected,
        main_pages,
        page_records,
        starts,
        positions,
        ratio,
    )
    assert (
        got_words.shape == (selected.shape[0], 512, 128)
        and got_words.dtype == jnp.int32
    )
    assert got_scales.shape == selected.shape and got_scales.dtype == jnp.float32
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(
        got_scales, jnp.where(valid, scales[safe], jnp.float32(0))
    )
    np.testing.assert_array_equal(
        jnp.where(valid[:, :, None], got_words, 0),
        jnp.where(valid[:, :, None], words[safe], 0),
    )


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
    swa = (
        jnp.asarray(
            rng.standard_normal((1 + requests * columns, PAGE, 512)) * 0.3, jnp.bfloat16
        )
        .at[0]
        .set(0)
    )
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
    """compress_ratio=None matches prepare_main_records for physical record IDs."""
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


def _make_1m_context_gather(page_records=256, pool_pages=512, lengths=None):
    """1M-context Decode inputs: a (48, 2048) page table (98,304 entries, 384 KiB) over
    a small physical pool. ``lengths`` (default 6 tokens per request) may contain zeros
    to model partial / drain batches; tokens past ``sum(lengths)`` are inactive padding.
    """
    tokens, requests, columns = 288, 48, 2048
    rng = np.random.default_rng(23)
    lengths = [6] * requests if lengths is None else list(lengths)
    assert len(lengths) == requests and sum(lengths) <= tokens
    starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    positions = np.zeros((tokens,), np.int32)
    for r in range(requests):
        first = 1_000_000 + 37 * r
        positions[starts[r] : starts[r + 1]] = first + np.arange(lengths[r])
    limit = (positions + 1) // RATIO
    main_pages = rng.integers(1, pool_pages, size=(requests, columns)).astype(np.int32)
    selected = np.full((tokens, 512), -1, np.int32)
    for t in range(int(starts[-1])):
        count = int(rng.integers(1, 513))
        selected[t, :count] = rng.choice(int(limit[t]), count, replace=False)
    latent = jnp.asarray(
        rng.standard_normal((pool_pages * page_records, 512)) * 0.3, jnp.bfloat16
    )
    words, scales = encode_csa2_kv(latent)
    words = words.at[0].set(-1)
    selected, main_pages = jnp.asarray(selected), jnp.asarray(main_pages)
    starts, positions = jnp.asarray(starts), jnp.asarray(positions)
    assert main_pages.shape == (48, 2048) and words.shape == (
        pool_pages * page_records,
        128,
    )
    assert v8_kernels.can_use_sc_gather_v8(selected, main_pages, page_records)
    return words, scales, selected, main_pages, starts, positions


def test_gather_for_csa2_1m_context_page_table(sparsecore_device):
    page_records = 256
    words, scales, selected, main_pages, starts, positions = _make_1m_context_gather(
        page_records
    )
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
    assert not v8_kernels.can_use_sc_gather_v8(
        selected, jnp.zeros((1, 4), jnp.int32), 64
    )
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


# ---------------------------------------------------------------------------
# Two-bank KV pools: main KV rows in (lo, hi) banks and SWA pages in (lo, hi) banks.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CASES))
def test_gather_for_csa2_two_bank(sparsecore_device, name):
    tokens, lengths, context = CASES[name]
    case = _two_bank_case(_make_case(tokens, lengths, context, seed=7))
    assert case["words_banks"][0].shape[0] != case["words_banks"][1].shape[0]
    _assert_two_bank_gather(
        case["words_banks"],
        case["scales_banks"],
        case["words"],
        case["scales"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )


@pytest.mark.parametrize("edge", ["all-bank-0", "all-bank-1", "all-invalid"])
def test_gather_for_csa2_two_bank_edge_splits(sparsecore_device, edge):
    tokens, lengths, context = CASES["verify-288"]
    base = _make_case(tokens, lengths, context, seed=19)
    total_pages = base["words"].shape[0] // PAGE
    case = _two_bank_case(base)
    split = case["split_pages"]
    pages = base["main_pages"]
    selected = case["selected"]
    if edge == "all-bank-0":
        main_pages = 1 + pages % (
            split - 1
        )  # combined pages 1 .. split - 1, all in bank 0
    elif edge == "all-bank-1":
        main_pages = (
            split + 1 + pages % (total_pages - split)
        )  # combined pages split + 1 .. total_pages
    else:
        main_pages = case["main_pages"]
        selected = jnp.full_like(selected, -1)
    main_pages = main_pages.astype(jnp.int32)
    _assert_two_bank_gather(
        case["words_banks"],
        case["scales_banks"],
        case["words"],
        case["scales"],
        selected,
        main_pages,
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    if edge == "all-invalid":
        _, scales, counts = v8_kernels.gather_csa2_kv_v8_for_csa2(
            case["words_banks"],
            case["scales_banks"],
            selected,
            main_pages,
            PAGE,
            case["starts"],
            case["positions"],
            RATIO,
        )
        np.testing.assert_array_equal(counts, 0)
        np.testing.assert_array_equal(scales, 0)


def test_gather_for_csa2_1m_context_two_bank(sparsecore_device):
    """1M-context decode (48 x 2048 page table, R = 256) with the pool split into two
    unequal banks.
    """
    page_records = 256
    words, scales, selected, main_pages, starts, positions = _make_1m_context_gather(
        page_records
    )
    main = _split_main_banks(words, scales, main_pages, page_records)
    assert main["words_banks"][0].shape[0] != main["words_banks"][1].shape[0]
    assert v8_kernels.can_use_sc_gather_v8(selected, main["main_pages"], page_records)
    _assert_two_bank_gather(
        main["words_banks"],
        main["scales_banks"],
        main["words"],
        main["scales"],
        selected,
        main["main_pages"],
        page_records,
        starts,
        positions,
        None,
    )


@pytest.mark.parametrize(
    "lengths_case",
    [
        [6] * 47 + [0],
        [6] * 26 + [0] * 22,
        [6] + [0] * 47,
        [0] * 48,
        [6] * 30 + [3, 1, 2, 1] + [0] * 14,
    ],
    ids=["47-active", "26-active", "1-active", "0-active", "mixed-drain"],
)
def test_gather_for_csa2_1m_context_two_bank_partial_drain(
    sparsecore_device, lengths_case
):
    """Partial / drain batches (inactive pad tokens) with a mpslice'd page table must
    not gather out of the worker's VMEM window.
    """
    page_records = 256
    words, scales, selected, main_pages, starts, positions = _make_1m_context_gather(
        page_records, lengths=lengths_case
    )
    main = _split_main_banks(words, scales, main_pages, page_records)
    assert v8_kernels.can_use_sc_gather_v8(selected, main["main_pages"], page_records)
    sliced, _ = v8_kernels._sc_mp_window(288, 48, main["main_pages"].shape[1])
    assert sliced
    _assert_two_bank_gather(
        main["words_banks"],
        main["scales_banks"],
        main["words"],
        main["scales"],
        selected,
        main["main_pages"],
        page_records,
        starts,
        positions,
        None,
    )


@pytest.mark.parametrize("name", ["verify-288", "prefill-2048", "packed-2048"])
def test_gather_then_csa2_two_bank_matches_pipeline(sparsecore_device, name):
    tokens, lengths, context = CASES[name]
    case = _two_bank_case(_make_case(tokens, lengths, context, seed=11))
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
        case["words_banks"],
        case["scales_banks"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    actual = csa2(
        case["q"],
        words,
        scales,
        case["swa_word_banks"],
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


@pytest.mark.parametrize("mode", ["direct", "reuse"])
def test_decode1_two_bank_matches_csa2(sparsecore_device, mode):
    case = _two_bank_case(
        _make_case(48, [1] * 48, [200 + 61 * r % 311 for r in range(48)], seed=13)
    )
    swa_banks = case["swa_word_banks"]
    assert v8_kernels.can_use_decode1_v8(case["q"], swa_banks, case["metadata"])
    words, scales_rows128 = v8_kernels.gather_csa2_kv_v8(
        case["words_banks"],
        case["scales_banks"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    assert scales_rows128.shape == (48 * 4, 128)
    scales_2d = scales_rows128.reshape(48, 512)
    counts = jnp.sum(scales_2d >= 0.0, axis=1, dtype=jnp.int32)
    clean = jnp.maximum(scales_2d, 0.0)
    expected = csa2(
        case["q"],
        words,
        clean,
        _pack_swa_words(case["swa"]),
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
    marked, lengths = (scales_rows128, None) if mode == "direct" else (clean, counts)
    actual = v8_kernels.attend_decode1_v8(
        case["q"],
        words,
        marked,
        swa_banks,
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
        CASES["verify-288"],
        CASES["prefill-2048"],
        (48, [1] * 48, [200 + 61 * r % 311 for r in range(48)]),
    ],
    ids=["verify-288", "prefill-2048", "decode-48"],
)
def test_swa_v8_two_bank_matches_csa2(tpu, tokens, lengths, context, words_pool):
    case = _make_case(tokens, lengths, context, seed=17)
    single = _pack_swa_words(case["swa"]) if words_pool else case["swa"]
    banks = _split_swa(single)
    assert banks[0].shape[0] != banks[1].shape[0]
    assert v8_kernels.can_use_swa_v8(case["q"], banks, case["metadata"])
    expected = csa2(
        case["q"],
        None,
        None,
        single,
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
        banks,
        case["metadata"],
        case["starts"],
        case["positions"],
        case["sink"],
        case["cos_sin"],
        SCALE,
    )
    _close(actual, expected)


@pytest.mark.parametrize(
    "name,lengths",
    [
        ("fast-partial", [6] * 40 + [0] * 8),
        ("general-mixed-drain", [6] * 30 + [3, 1, 2, 1] + [0] * 14),
        ("general-single-req", [5] + [0] * 47),
        ("general-empty", [0] * 48),
    ],
    ids=["fast-partial", "general-mixed-drain", "general-single-req", "general-empty"],
)
def test_swa_v8_verify6_two_bank_drain_and_general_path(tpu, name, lengths):
    context = [300 + 37 * r % 97 for r in range(48)]
    case = _make_case(288, lengths, context, seed=19)
    single = _pack_swa_words(case["swa"])
    banks = _split_swa(single)
    assert banks[0].shape[0] != banks[1].shape[0]
    assert v8_kernels.can_use_swa_v8(case["q"], banks, case["metadata"])
    expected = csa2(
        case["q"],
        None,
        None,
        single,
        case["starts"],
        case["positions"],
        case["sink"],
        _inverse_rope(case["cos_sin"], case["positions"]),
        swa_metadata=case["metadata"],
        scale=SCALE,
        bq=6,
    )
    actual = v8_kernels.attend_swa_v8(
        case["q"],
        banks,
        case["metadata"],
        case["starts"],
        case["positions"],
        case["sink"],
        case["cos_sin"],
        SCALE,
    )
    _close(actual, expected)


@pytest.mark.parametrize("active_reqs", [47, 26, 1, 0])
def test_decode1_two_bank_partial_drain(tpu, active_reqs):
    lengths = [1] * active_reqs + [0] * (48 - active_reqs)
    case = _two_bank_case(
        _make_case(48, lengths, [200 + 61 * r % 311 for r in range(48)], seed=29)
    )
    swa_banks = case["swa_word_banks"]
    assert v8_kernels.can_use_decode1_v8(case["q"], swa_banks, case["metadata"])
    words, scales_rows128 = v8_kernels.gather_csa2_kv_v8(
        case["words_banks"],
        case["scales_banks"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    actual = v8_kernels.attend_decode1_v8(
        case["q"],
        words,
        scales_rows128,
        swa_banks,
        case["metadata"],
        case["starts"],
        case["positions"],
        case["sink"],
        case["cos_sin"],
        SCALE,
        main_lengths=None,
    )
    if active_reqs == 0:
        out = np.asarray(actual, np.float32)
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(out, np.zeros_like(out))
        return
    scales_2d = scales_rows128.reshape(48, 512)
    counts = jnp.sum(scales_2d >= 0.0, axis=1, dtype=jnp.int32)
    expected = csa2(
        case["q"],
        words,
        jnp.maximum(scales_2d, 0.0),
        _pack_swa_words(case["swa"]),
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
    _close(actual, expected)


_DIRTY_BF16_BITS = (0x7FC0, 0x7F80, 0xFF80, 0x7FA1)  # NaN, +Inf, -Inf, other NaN


def _with_min_visible(case, back):
    """Set the per-request minimum visible position to ``first position - back``."""
    starts = np.asarray(case["starts"])
    positions = np.asarray(case["positions"])
    first = positions[np.minimum(starts[:-1], positions.shape[0] - 1)]
    live = starts[1:] > starts[:-1]
    min_vis = np.where(live, np.maximum(first - back, 0), 0).astype(np.int32)
    out = dict(case)
    out["metadata"] = case["metadata"].at[:, 1].set(jnp.asarray(min_vis))
    return out


def _dirty_swa(case):
    """The SWA pool with BF16 NaN/Inf in page 0 and in every row no query reads.

    A row is kept only when some query of the batch has it inside its window
    [max(0, pos - 127, min_vis), pos]; all other rows (null page 0, unwritten tokens
    after the last position, positions below min_vis, unreferenced pages) get cycling
    NaN / +Inf / -Inf bit patterns.
    """
    meta = np.asarray(case["metadata"])
    positions = np.asarray(case["positions"])
    starts = np.asarray(case["starts"])
    swa = case["swa"]
    needed = np.zeros(swa.shape[:2], bool)
    for r in range(starts.shape[0] - 1):
        first_page = int(meta[r, 0]) // PAGE
        for t in range(int(starts[r]), int(starts[r + 1])):
            pos = int(positions[t])
            for key in range(max(0, pos - 127, int(meta[r, 1])), pos + 1):
                page = int(meta[r, 2 + key // PAGE - first_page])
                needed[page, key % PAGE] = True
    needed[0] = False
    table = jnp.asarray(_DIRTY_BF16_BITS, jnp.uint16)
    index = (np.arange(swa.shape[0] * PAGE) % len(_DIRTY_BF16_BITS)).reshape(
        swa.shape[:2]
    )
    bits = jnp.broadcast_to(table[jnp.asarray(index)][:, :, None], swa.shape)
    dirty = jax.lax.bitcast_convert_type(bits, jnp.bfloat16)
    out = jnp.where(jnp.asarray(needed)[:, :, None], swa, dirty)
    assert not bool(jnp.all(jnp.isfinite(out.astype(jnp.float32))))
    assert not bool(jnp.any(jnp.isfinite(out[0].astype(jnp.float32))))
    return out


def _dirty_pools(case, words_pool, two_banks):
    """(kernel pool, clean reference pool) in the requested layout and bank count."""
    clean = _pack_swa_words(case["swa"]) if words_pool else case["swa"]
    dirty = _dirty_swa(case)
    dirty = _pack_swa_words(dirty) if words_pool else dirty
    if two_banks:
        banks = _split_swa(dirty)
        assert banks[0].shape[0] != banks[1].shape[0]
        return banks, clean
    return dirty, clean


def _dirty_swa_expected(case, clean, tokens, **kwargs):
    return csa2(
        case["q"],
        kwargs.pop("words", None),
        kwargs.pop("scales", None),
        clean,
        case["starts"],
        case["positions"],
        case["sink"],
        _inverse_rope(case["cos_sin"], case["positions"]),
        swa_metadata=case["metadata"],
        scale=SCALE,
        bq=6 if tokens <= 384 else 16,
        **kwargs,
    )


@pytest.mark.parametrize("two_banks", [False, True], ids=["1-bank", "2-bank"])
@pytest.mark.parametrize("words_pool", [False, True], ids=["bf16-swa", "int32-swa"])
@pytest.mark.parametrize("active_reqs", [48, 26, 1])
def test_decode1_dirty_swa_is_nan_safe(
    sparsecore_device, active_reqs, words_pool, two_banks
):
    lengths = [1] * active_reqs + [0] * (48 - active_reqs)
    case = _make_case(48, lengths, [200 + 61 * r % 311 for r in range(48)], seed=31)
    case = _with_min_visible(case, 40)
    swa, clean = _dirty_pools(case, words_pool, two_banks)
    assert v8_kernels.can_use_decode1_v8(case["q"], swa, case["metadata"])
    words, scales_rows128 = v8_kernels.gather_csa2_kv_v8(
        case["words"],
        case["scales"],
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    scales_2d = scales_rows128.reshape(48, 512)
    counts = jnp.sum(scales_2d >= 0.0, axis=1, dtype=jnp.int32)
    expected = _dirty_swa_expected(
        case,
        clean,
        48,
        words=words,
        scales=jnp.maximum(scales_2d, 0.0),
        main_lengths=counts,
        compress_ratio=RATIO,
    )
    actual = v8_kernels.attend_decode1_v8(
        case["q"],
        words,
        scales_rows128,
        swa,
        case["metadata"],
        case["starts"],
        case["positions"],
        case["sink"],
        case["cos_sin"],
        SCALE,
        main_lengths=None,
    )
    assert bool(jnp.all(jnp.isfinite(actual.astype(jnp.float32))))
    _close(actual, expected)


@pytest.mark.parametrize("two_banks", [False, True], ids=["1-bank", "2-bank"])
@pytest.mark.parametrize("words_pool", [False, True], ids=["bf16-swa", "int32-swa"])
@pytest.mark.parametrize(
    "lengths",
    [
        [6] * 48,
        [6] * 40 + [0] * 8,
        [6] * 30 + [3, 1, 2, 1] + [0] * 14,
        [5] + [0] * 47,
    ],
    ids=["fast-full", "fast-partial", "general-mixed-drain", "general-single-req"],
)
def test_swa_verify6_dirty_swa_is_nan_safe(tpu, lengths, words_pool, two_banks):
    context = [300 + 37 * r % 97 for r in range(48)]
    case = _with_min_visible(_make_case(288, lengths, context, seed=37), 20)
    swa, clean = _dirty_pools(case, words_pool, two_banks)
    assert v8_kernels.can_use_swa_v8(case["q"], swa, case["metadata"])
    expected = _dirty_swa_expected(case, clean, 288)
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
    assert bool(jnp.all(jnp.isfinite(actual.astype(jnp.float32))))
    _close(actual, expected)


@pytest.mark.parametrize("two_banks", [False, True], ids=["1-bank", "2-bank"])
@pytest.mark.parametrize("words_pool", [False, True], ids=["bf16-swa", "int32-swa"])
@pytest.mark.parametrize(
    "tokens,lengths,context",
    [
        (48, [1] * 48, [200 + 61 * r % 311 for r in range(48)]),
        (200, [200], [1000]),
        (2048, [2048], [3000]),
        (2048, [700, 1, 500, 800, 47], [900, 5000, 130, 2000, 77]),
        (512, [300, 100, 100], [64, 700, 1001]),
    ],
    ids=["bq1-T48", "bq6-T200", "bq8-prefill-2048", "bq8-ragged-2048", "bq8-T512"],
)
def test_swa_generic_dirty_swa_is_nan_safe(
    tpu, tokens, lengths, context, words_pool, two_banks
):
    """Tiles of one request share 64-token pages through ``cached_pid``: a mask that
    modified the cached VMEM page in place would corrupt the later tiles, whose queries
    read rows that were out of window for the earlier tiles.
    """
    case = _make_case(tokens, lengths, context, seed=41)
    swa, clean = _dirty_pools(case, words_pool, two_banks)
    assert v8_kernels.can_use_swa_v8(case["q"], swa, case["metadata"])
    expected = _dirty_swa_expected(case, clean, tokens)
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
    assert bool(jnp.all(jnp.isfinite(actual.astype(jnp.float32))))
    _close(actual, expected)


def test_can_use_v8_swa_bank_tuples(tpu):
    """Two valid, matching banks are accepted; mismatched banks and longer tuples are
    rejected.
    """
    q = jnp.zeros((48, 64, 512), jnp.bfloat16)
    meta = jnp.zeros((48, 4), jnp.int32)
    bf16 = jnp.zeros((3, 64, 512), jnp.bfloat16)
    words = jnp.zeros((3, 128, 128), jnp.int32)
    for check in (v8_kernels.can_use_decode1_v8, v8_kernels.can_use_swa_v8):
        assert check(q, (bf16, bf16[:2]), meta)
        assert check(q, (words, words[:1]), meta)
        assert not check(q, (bf16, words), meta)
        assert not check(q, (bf16, bf16, bf16), meta)
        assert not check(q, (bf16, bf16[:0]), meta)


@pytest.mark.cpu_test
def test_valid_swa_pages_bank_tuples():
    bf16 = jnp.zeros((3, 64, 512), jnp.bfloat16)
    words = jnp.zeros((3, 128, 128), jnp.int32)
    assert v8_kernels._valid_swa_pages(bf16) and v8_kernels._valid_swa_pages(words)
    assert v8_kernels._valid_swa_pages((bf16, bf16[:2]))
    assert v8_kernels._valid_swa_pages((words, words[:1]))
    assert not v8_kernels._valid_swa_pages((bf16, words))
    assert not v8_kernels._valid_swa_pages(
        (bf16, jnp.zeros((2, 32, 512), jnp.bfloat16))
    )
    assert not v8_kernels._valid_swa_pages((bf16, bf16, bf16))
    assert not v8_kernels._valid_swa_pages((bf16, bf16[:0]))
    assert not v8_kernels._valid_swa_pages(jnp.zeros((3, 64, 512), jnp.float32))
    with pytest.raises(ValueError):
        v8_kernels._normalize_main_banks((bf16, bf16), bf16)
    with pytest.raises(ValueError):
        v8_kernels._normalize_main_banks(
            (words, words), (jnp.zeros((3,)), jnp.zeros((2,)))
        )


@pytest.mark.cpu_test
def test_cpu_fallback_two_bank_gather_matches_single_bank():
    """The XLA fallback of gather_csa2_kv_v8 gives identical rows for two banks and the
    combined pool.
    """
    if jax.default_backend() == "tpu":
        pytest.skip("CPU fallback check")
    case = _two_bank_case(
        _make_case(288, [6] * 48, [300 + 37 * r % 97 for r in range(48)], seed=5)
    )
    args = (
        case["selected"],
        case["main_pages"],
        PAGE,
        case["starts"],
        case["positions"],
        RATIO,
    )
    one = v8_kernels.gather_csa2_kv_v8(case["words"], case["scales"], *args)
    two = v8_kernels.gather_csa2_kv_v8(case["words_banks"], case["scales_banks"], *args)
    scales_one = one[1].reshape(288, 512)
    scales_two = two[1].reshape(288, 512)
    valid = scales_one >= 0
    np.testing.assert_array_equal(scales_two, scales_one)
    np.testing.assert_array_equal(
        jnp.where(valid[:, :, None], two[0], 0), jnp.where(valid[:, :, None], one[0], 0)
    )
    _assert_two_bank_gather(
        case["words_banks"], case["scales_banks"], case["words"], case["scales"], *args
    )
