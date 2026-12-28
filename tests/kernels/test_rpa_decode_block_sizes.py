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
"""RPA v3 default decode block sizes and chunked decode.

On v6 the decode compute block is at most 4096 tokens (or the whole fetch
block) even when the fetch block grows to max-model-len, and the sizes still
satisfy the kernel's own checks (``bkv_sz % bkv_csz == 0``,
``bkv_csz % page_size == 0``). v5 keeps one compute
chunk per fetch block. The TPU tests run decode with explicit chunked block
sizes against the one-chunk kernel and the reference, without and with a
sliding window, with one or several fetch blocks per request. With a window,
decode skips the chunks and pages before the window; KV there is NaN, so
reading it shows up. MIXED with a window keeps its old path (it reads that KV)
and is checked against the one-chunk kernel and the reference.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K

KV_DTYPES = [jnp.bfloat16, jnp.float8_e4m3fn]


def _decode_sizes(monkeypatch, tpu_version, page_size, pages_per_seq, kv_dtype):
    monkeypatch.setattr(K, "get_tpu_version", lambda: tpu_version)
    return K.get_default_block_sizes(
        jnp.bfloat16,
        kv_dtype,
        16,  # actual_num_q_heads
        2,  # actual_num_kv_heads
        256,  # head_dim
        page_size,
        64,  # max_num_tokens
        64,  # max_num_seqs
        pages_per_seq,
        case=K.RpaCase.DECODE,
    )


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize(
    "page_size, pages_per_seq, expected_bf16, expected_fp8",
    # (bkv_sz, bkv_csz). The fetch block is the v5 one (min(16-bit: 8192,
    # 8-bit: 16384 tokens, max_kv), page-aligned); 8232 and 8208 tokens are
    # not a multiple of the cap; 128 and 640 tokens fit one chunk.
    [
        (16, 512, (8192, 4096), (8192, 4096)),
        (128, 64, (8192, 4096), (8192, 4096)),
        (256, 32, (8192, 4096), (8192, 4096)),
        (392, 21, (8232, 2744), (8232, 2744)),
        (1024, 8, (8192, 4096), (8192, 4096)),
        (16, 8, (128, 128), (128, 128)),
        (128, 5, (640, 640), (640, 640)),
        (16, 513, (8192, 4096), (8208, 2736)),
    ],
)
def test_v6_decode_block_sizes(
    monkeypatch, kv_dtype, page_size, pages_per_seq, expected_bf16, expected_fp8
):
    bs = _decode_sizes(monkeypatch, 6, page_size, pages_per_seq, kv_dtype)
    expected = expected_bf16 if kv_dtype == jnp.bfloat16 else expected_fp8
    assert (bs["bkv_sz"], bs["bkv_csz"]) == expected
    v5 = _decode_sizes(monkeypatch, 5, page_size, pages_per_seq, kv_dtype)
    assert bs["bkv_sz"] == v5["bkv_sz"]


@pytest.mark.parametrize(
    "bkv_sz, page_size, expected",
    [
        # Not a multiple of the cap: a smaller chunk, the same fetch block.
        (6144, 128, (3072, 6144)),
        (10240, 128, (2560, 10240)),
        (8208, 16, (2736, 8208)),
        (32640, 544, (3264, 32640)),
        (16384, 128, (4096, 16384)),
        (8192, 1024, (4096, 8192)),
        (16384, 8192, (8192, 16384)),  # page above the cap: one page
        (6100, 128, (3072, 6144)),  # not page-aligned: aligned up first
        (6144, 2048, (2048, 6144)),  # chunk of exactly half the cap is kept
        # No page-multiple divisor of at least half the cap: one chunk.
        (8576, 128, (8576, 8576)),  # 67 pages
        (32536, 392, (32536, 32536)),  # 83 pages
        (6096, 2032, (6096, 6096)),  # 2032 < 2048
        # At most the cap: one chunk.
        (640, 128, (640, 640)),
        (4096, 16, (4096, 4096)),
        (600, 200, (600, 600)),
    ],
)
def test_v6_decode_chunk_divides_fetch_block(bkv_sz, page_size, expected):
    assert K._decode_compute_block(bkv_sz, page_size) == expected


@pytest.mark.parametrize(
    "tpu_version, q_dtype, max_kv_len, bkv_csz, sliding_window, expected",
    [
        (6, jnp.bfloat16, 16384, 4096, None, jnp.int16),
        (6, jnp.bfloat16, 32752, 32752, None, jnp.int16),
        (7, jnp.bfloat16, 32536, 32536, None, jnp.int16),
        (6, jnp.bfloat16, 32752, 512, None, jnp.int32),  # chunks end at 32768
        # The last 3920-token chunk of 83 pages of 392 ends at 35280.
        (6, jnp.bfloat16, 32536, 3920, None, jnp.int32),
        (6, jnp.bfloat16, 32640, 3808, None, jnp.int32),
        # The window is added to the KV positions.
        (6, jnp.bfloat16, 16384, 4096, 16383, jnp.int16),
        (6, jnp.bfloat16, 16384, 4096, 16384, jnp.int32),
        (6, jnp.bfloat16, 32768, 4096, 1, jnp.int32),
        (6, jnp.bfloat16, 32769, 4096, None, jnp.int32),
        (6, jnp.float32, 1024, 512, None, jnp.int32),
        (5, jnp.bfloat16, 1024, 512, None, jnp.int32),
    ],
)
def test_kv_span_dtype_is_int16_only_without_wrap(
    monkeypatch, tpu_version, q_dtype, max_kv_len, bkv_csz, sliding_window, expected
):
    monkeypatch.setattr(K, "get_tpu_version", lambda: tpu_version)
    assert K._kv_span_dtype(q_dtype, max_kv_len, bkv_csz, sliding_window) == expected


@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
def test_v5_decode_keeps_one_chunk_per_fetch_block(monkeypatch, kv_dtype):
    bs = _decode_sizes(monkeypatch, 5, 16, 512, kv_dtype)
    assert bs["bkv_csz"] == bs["bkv_sz"]


@pytest.mark.parametrize(
    "bkv_sz, bkv_csz, cap_tokens, expected",
    [
        # Page size 200: chunk 400, draft cap 1000 -> fetch 800, not 1000.
        (8000, 400, 1000, (800, 400)),
        (8192, 512, 1024, (1024, 512)),
        # Cap below one chunk: the chunk shrinks to the cap.
        (8192, 512, 256, (256, 256)),
        # One chunk per fetch block (v5, v7): unchanged by rounding.
        (8192, 8192, 1024, (1024, 1024)),
    ],
)
def test_cap_kv_block_keeps_fetch_block_a_multiple_of_chunk(
    bkv_sz, bkv_csz, cap_tokens, expected
):
    bs = {"bq_sz": 1, "bkv_sz": bkv_sz, "bq_csz": 1, "bkv_csz": bkv_csz}
    _, bkv, _, csz = K._cap_kv_block(bs, cap_tokens)
    assert (bkv, csz) == expected
    assert bkv % csz == 0


def _require_tpu() -> None:
    try:
        backend = jax.default_backend()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.fail(f"JAX TPU backend failed to initialize: {exc}")
    if backend != "tpu":
        pytest.skip(f"Requires TPU backend, found {backend!r}.")


_WINDOW, _PAGE_SIZE, _PAGES_PER_SEQ, _CSZ = 1024, 16, 512, 512
# (q_len, kv_len) per request: below one chunk, exactly one 4096-token chunk,
# across chunks, near max_kv (8192).
_DECODE = ((1, 37), (1, 4096), (1, 4097), (1, 6000), (1, 8000))
# The window of a request's first query starts at kv_len - q_len - window + 1,
# its first visible KV position: 3072 puts that exactly on the 2048-token fetch
# block boundary (the whole first fetch block is skipped), 37, 900 and 1024 are
# inside the window, and the rest skip part of a fetch block.
_SW_DECODE = (
    (1, 3072),
    (1, 5000),
    (1, 8000),
    (1, 900),
    (1, 1024),
    (1, 1300),
    (1, 2049),
    (1, 37),
)
# Multi-token rows; those longer than 64 tokens span several query blocks.
_SW_MIXED = (
    (300, 4900),
    (40, 3111),
    (64, 1500),
    (17, 900),
    (128, 8000),
    (200, 6700),
    (100, 2200),
)


def _run_rpa(
    seqs,
    case,
    block_sizes,
    kv_dtype,
    *,
    sliding_window=_WINDOW,
    skip_kv_update=False,
    nan_before_window=False,
    page_size=_PAGE_SIZE,
    pages_per_seq=_PAGES_PER_SEQ,
    num_kv_heads=2,
    edit_kv=None,
):
    """Output rows of the kernel with ``block_sizes`` (bq_sz, bkv_sz, bq_csz,
    bkv_csz), with the default sizes ("default"), or of the reference (None).
    ``edit_kv(k_cache, v_cache, query, slot)`` may overwrite the random data."""
    rng = np.random.default_rng(2)
    num_q_heads, head_dim = 4 * num_kv_heads, 128
    num_seqs = len(seqs)
    max_num_seqs = num_seqs + 2  # with padding rows
    num_tokens = sum(q for q, _ in seqs) + 5  # with padding tokens
    num_pages = max_num_seqs * pages_per_seq + 3
    pages = rng.permutation(num_pages)[: max_num_seqs * pages_per_seq]

    def r(*shape):
        return (rng.standard_normal(shape) * 0.5).astype(np.float32)

    def merged(k, v):
        return np.array(
            K.merge_kv(jnp.asarray(k, kv_dtype), jnp.asarray(v, kv_dtype)).astype(
                jnp.float32
            )
        )

    def slot(i, pos):  # row of request i's KV position pos in the flat cache
        return pages[i * pages_per_seq + pos // page_size] * page_size + (
            pos % page_size
        )

    k_cache = r(num_pages * page_size, num_kv_heads, head_dim)
    v_cache = r(num_pages * page_size, num_kv_heads, head_dim)
    query = r(num_tokens, num_q_heads, head_dim)
    if edit_kv is not None:
        edit_kv(k_cache, v_cache, query, slot)
    flat = merged(k_cache, v_cache)
    keys = r(num_tokens, num_kv_heads, head_dim)
    values = r(num_tokens, num_kv_heads, head_dim)
    cu_q_lens = np.cumsum([0] + [q for q, _ in seqs]).tolist()
    if skip_kv_update:
        # KV-sharing layer: the new tokens are already in the cache.
        new_kv = merged(keys, values)
        for i, (q_len, kv_len) in enumerate(seqs):
            for j in range(q_len):
                flat[slot(i, kv_len - q_len + j)] = new_kv[cu_q_lens[i] + j]
    if nan_before_window:
        # The chunks before the window of a request's first query are never
        # read: fill them with NaN, so reading one shows up. Only BF16 KV
        # catches a read: with FP8 KV a NaN page read and masked leaves the
        # output unchanged.
        for i, (q_len, kv_len) in enumerate(seqs):
            unread = max(kv_len - q_len - sliding_window + 1, 0) // _CSZ * _CSZ
            for pos in range(unread):
                flat[slot(i, pos)] = np.nan
    cache = flat.reshape(
        K.get_kv_cache_shape(num_pages, page_size, num_kv_heads, head_dim, kv_dtype)
    )
    kv_lens = [kv for _, kv in seqs] + [0] * (max_num_seqs - num_seqs)
    cu_q_lens += [cu_q_lens[-1]] * (max_num_seqs + 1 - len(cu_q_lens))
    distribution = [num_seqs] * 3 if case == "decode" else [0, 0, num_seqs]

    kwargs = {}
    if block_sizes is None:
        fn = K.ref_ragged_paged_attention
    else:
        fn = K.ragged_paged_attention
        if block_sizes != "default":
            _, bkv_sz, _, bkv_csz = block_sizes
            kwargs = dict(
                d_block_sizes=(1, bkv_sz, 1, bkv_csz),
                m_block_sizes=block_sizes,
            )
    out, _ = fn(
        jnp.asarray(query, jnp.bfloat16),
        jnp.asarray(keys, kv_dtype),
        jnp.asarray(values, kv_dtype),
        jnp.asarray(cache, kv_dtype),
        jnp.asarray(kv_lens, jnp.int32),
        jnp.asarray(pages, jnp.int32),
        jnp.asarray(cu_q_lens, jnp.int32),
        jnp.asarray(distribution, jnp.int32),
        sm_scale=head_dim**-0.5,
        sliding_window=sliding_window,
        skip_kv_update=skip_kv_update,
        **kwargs,
    )
    return np.asarray(out.astype(jnp.float32))[: sum(q for q, _ in seqs)]


# With q_scale None the reference casts only the softmax weights to the KV
# dtype (not q), so with an fp8 cache it is coarser than the kernel; over the
# ~870k MIXED outputs a few fp8 elements land just past 6e-2.
def _ref_atol(kv_dtype):
    return 1e-1 if kv_dtype == jnp.float8_e4m3fn else 2e-2


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
def test_chunked_decode_matches_reference_with_long_fetch_block(kv_dtype):
    """Runs the v6 chunk loop with explicit block sizes, so it covers the
    chunked path on any TPU generation (the default sizes only chunk on v6)."""
    _require_tpu()
    bkv_csz, bkv_sz = K._decode_compute_block(_PAGES_PER_SEQ * _PAGE_SIZE, _PAGE_SIZE)
    assert bkv_sz == 8192 and bkv_csz < bkv_sz

    def run(block_sizes):
        return _run_rpa(_DECODE, "decode", block_sizes, kv_dtype, sliding_window=None)

    chunked = run((1, bkv_sz, 1, bkv_csz))
    np.testing.assert_allclose(chunked, run((1, bkv_sz, 1, bkv_sz)), atol=1e-2)
    np.testing.assert_allclose(chunked, run(None), atol=_ref_atol(kv_dtype))
    # The default sizes take the same path on v6.
    if K.get_tpu_version() == 6:
        np.testing.assert_allclose(run("default"), chunked, atol=1e-6)


# 16384-token max_kv in 128-token pages: (16384, 4096) on v6.
_DECODE_16K = ((1, 37), (1, 4096), (1, 4097), (1, 9000), (1, 16384))


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
def test_default_decode_at_16k_matches_one_chunk_and_reference(kv_dtype):
    """The v6 default decode sizes at 16k max_kv; other generations (per-PR CI)
    pass the same sizes explicitly, so the chunked path always runs."""
    _require_tpu()
    if K.get_tpu_version() == 6:
        bs = K.get_default_block_sizes(
            jnp.bfloat16, kv_dtype, 8, 2, 128, 128, 16, 8, 128, case=K.RpaCase.DECODE
        )
        assert (bs["bkv_sz"], bs["bkv_csz"]) == (16384, 4096)

    def run(block_sizes):
        return _run_rpa(
            _DECODE_16K,
            "decode",
            block_sizes,
            kv_dtype,
            sliding_window=None,
            page_size=128,
            pages_per_seq=128,
        )

    chunked = run("default" if K.get_tpu_version() == 6 else (1, 16384, 1, 4096))
    np.testing.assert_allclose(chunked, run((1, 16384, 1, 16384)), atol=1e-2)
    np.testing.assert_allclose(chunked, run(None), atol=_ref_atol(kv_dtype))


def _hot(k_cache, v_cache, query, slot, positions, sign):
    """Request 0 attends almost only to ``positions`` (score ~22 against ~0
    elsewhere), whose values are ``sign`` in every element."""
    query[0] = 0.0
    query[0, :, 0] = 16.0
    for pos in positions:
        k_cache[slot(0, pos)] = 0.0
        k_cache[slot(0, pos), :, 0] = 16.0
        v_cache[slot(0, pos)] = sign


@pytest.mark.tpu_test
@pytest.mark.parametrize("sliding_window", [None, 2048])
def test_kv_positions_do_not_wrap_past_int16(sliding_window):
    """83 pages of 392 tokens (32536) in (7840, 3920) blocks. The last chunk
    starts at 31360 and ends at 35280; with int16 positions, 32768 and up wrap
    negative and pass the length mask, so stale VMEM rows (block offsets 1408
    to 3919 of an earlier fetch) join the softmax. Request 0 attends equally to
    +1 values at those offsets of every earlier block and to -1 values
    elsewhere, so its output is 0 and those stale rows move it by about +0.1.
    With the window, k_span + 2048 wraps from 30720 on and would mask out the
    only attended (+1) keys, 30800-31299. The v6 defaults for this shape are
    one 32536-token chunk, hence explicit sizes."""
    _require_tpu()
    if K.get_tpu_version() < 6:
        pytest.skip("int16 KV positions are used on v6 and later only.")
    if sliding_window is None:
        blocks = [b * 7840 for b in range(4)]
        plus = [b + o for b in blocks for o in range(1408, 3920)]
        minus = [b + o for b in blocks for o in range(4000, 6512)]
    else:
        plus, minus = list(range(30800, 31300)), []

    def edit_kv(k_cache, v_cache, query, slot):
        _hot(k_cache, v_cache, query, slot, plus, 1.0)
        _hot(k_cache, v_cache, query, slot, minus, -1.0)

    def run(block_sizes):
        return _run_rpa(
            ((1, 32536), (1, 500)),
            "decode",
            block_sizes,
            jnp.bfloat16,
            sliding_window=sliding_window,
            page_size=392,
            pages_per_seq=83,
            num_kv_heads=1,
            edit_kv=edit_kv,
        )

    ref = run(None)
    expected = 0.0 if sliding_window is None else 1.0
    np.testing.assert_allclose(ref[0], expected, atol=1e-2)
    np.testing.assert_allclose(
        run((1, 7840, 1, 3920)), ref, atol=_ref_atol(jnp.bfloat16)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("kv_dtype", KV_DTYPES)
@pytest.mark.parametrize("skip_kv_update", [False, True])
@pytest.mark.parametrize("bkv_sz", [2048, 8192])
@pytest.mark.parametrize("case", ["decode", "mixed"])
def test_sliding_window_skips_only_unread_kv(case, bkv_sz, skip_kv_update, kv_dtype):
    """Sliding-window attention with several compute chunks per fetch block and
    one or several fetch blocks per request. Decode skips the KV before the
    window, which is NaN: the output must equal the output on a clean cache bit
    for bit. MIXED keeps its old path (it reads that KV, so no NaN there). Both
    must match the one-chunk kernel and the reference."""
    _require_tpu()
    seqs = _SW_DECODE if case == "decode" else _SW_MIXED
    bq_sz = 1 if case == "decode" else 64
    bq_csz = 1 if case == "decode" else 32
    chunked_sizes = (bq_sz, bkv_sz, bq_csz, _CSZ)
    one_chunk_sizes = (bq_sz, bkv_sz, bq_csz, bkv_sz)

    def run(block_sizes, nan_before_window=False):
        return _run_rpa(
            seqs,
            case,
            block_sizes,
            kv_dtype,
            skip_kv_update=skip_kv_update,
            nan_before_window=nan_before_window,
        )

    chunked = run(chunked_sizes)
    if case == "decode":
        chunked_nan = run(chunked_sizes, nan_before_window=True)
        assert np.isfinite(chunked_nan).all()
        np.testing.assert_array_equal(chunked_nan, chunked)
    np.testing.assert_allclose(chunked, run(one_chunk_sizes), atol=1e-2)
    np.testing.assert_allclose(chunked, run(None), atol=_ref_atol(kv_dtype))
