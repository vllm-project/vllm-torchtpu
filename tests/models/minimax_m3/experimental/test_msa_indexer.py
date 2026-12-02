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
"""MSA indexer block scores (interpret mode) against a numpy reference."""

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from tests.models.minimax_m3.experimental.packing import (
    CACHE_DTYPES,
    PACKING,
    pack,
    rounded,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_fp4, msa_indexer
from vllm_torchtpu.models.minimax_m3.experimental.kernels.msa_indexer import (
    block_scores,
)

PAGE = 128
HEAD_DIM = 128
PAGES_PER_SEQ = 8
MAX_SEQS = 4
NUM_PAGES = 40


@pytest.mark.parametrize("kernel", ["v1", "v2", "v3"])
@pytest.mark.parametrize("dtype", CACHE_DTYPES)
@pytest.mark.parametrize(
    "q_lens,ctx_lens,block_q,large_block_q,pages_per_step",
    [
        # small (decode, 3 tokens) and large (130 tokens: 3 large tiles)
        ([1, 130, 3], [300, 200, 0], 64, 48, 4),
        ([1, 1], [1000, 5], 128, 512, 2),  # small class only, page groups
    ],
)
def test_matches_reference(
    q_lens, ctx_lens, block_q, large_block_q, pages_per_step, dtype, kernel
):
    rng = np.random.default_rng(len(q_lens))
    num_seqs = len(q_lens)
    num_real = sum(q_lens)
    num_tokens = num_real + 5
    seq_lens = np.zeros(MAX_SEQS, np.int32)
    seq_lens[:num_seqs] = np.array(ctx_lens) + np.array(q_lens)
    cu_q = np.full(MAX_SEQS + 1, num_real, np.int32)
    cu_q[: num_seqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    tables = np.zeros((MAX_SEQS, PAGES_PER_SEQ), np.int32)
    tables[:num_seqs] = rng.permutation(np.arange(1, NUM_PAGES))[
        : num_seqs * PAGES_PER_SEQ
    ].reshape(num_seqs, PAGES_PER_SEQ)
    keys = rounded(rng.standard_normal((NUM_PAGES, PAGE, HEAD_DIM)), dtype)
    cache = pack(keys, dtype)
    index_q = jnp.asarray(rng.standard_normal((num_tokens, 1, HEAD_DIM))).astype(
        jnp.bfloat16
    )

    scores = block_scores(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        block_q=block_q,
        large_block_q=large_block_q,
        pages_per_step=pages_per_step,
        small_pages_per_step=pages_per_step,
        kernel=kernel,
        large_kernel=kernel,
        interpret=True,
    )

    queries = np.asarray(index_q.astype(jnp.float32))[:, 0]
    scores = np.asarray(scores)[:, 0]
    for r in range(num_seqs):
        num_pages = -(-seq_lens[r] // PAGE)
        for t in range(cu_q[r], cu_q[r + 1]):
            for b in range(num_pages):
                expected = (keys[tables[r, b]] @ queries[t]).max()
                np.testing.assert_allclose(scores[t, b], expected, rtol=1e-5, atol=1e-4)


def _served_case(q_lens, ctx_lens, cache_kind, seed, *, pages_per_seq: int = 384):
    """Batch metadata, cache and dequantized keys at the served page group:
    384 pages per request by default, so the v3 ring runs several 128-page groups."""
    rng = np.random.default_rng(seed)
    num_pages = max(1200, len(q_lens) * pages_per_seq + 16)
    num_seqs, max_seqs = len(q_lens), 4
    num_real = sum(q_lens)
    seq_lens = np.zeros(max_seqs, np.int32)
    seq_lens[:num_seqs] = np.array(ctx_lens) + np.array(q_lens)
    cu_q = np.full(max_seqs + 1, num_real, np.int32)
    cu_q[: num_seqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    tables = np.zeros((max_seqs, pages_per_seq), np.int32)
    tables[:num_seqs] = rng.permutation(np.arange(1, num_pages))[
        : num_seqs * pages_per_seq
    ].reshape(num_seqs, pages_per_seq)
    raw = rng.standard_normal((num_pages, PAGE, HEAD_DIM))
    if cache_kind == "fp4":
        nib, scale = msa_fp4.quantize(jnp.asarray(raw, jnp.float32))
        cache = msa_fp4.pack_rows(nib, scale)
        keys = np.asarray(msa_fp4.dequantize(nib, scale))
    else:
        keys = rounded(raw, cache_kind)
        cache = pack(keys, cache_kind)
    index_q = jnp.asarray(rng.standard_normal((num_real + 5, 1, HEAD_DIM))).astype(
        jnp.bfloat16
    )
    return index_q, cache, keys, seq_lens, tables, cu_q, num_seqs


def _assert_served_matches(
    index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, cache_kind
) -> None:
    queries = np.asarray(index_q.astype(jnp.float32))[:, 0]
    scores_np = np.asarray(scores)[:, 0]
    tol = (
        {"rtol": 2e-2, "atol": 5e-2}
        if cache_kind == "fp4"
        else {"rtol": 1e-4, "atol": 1e-3}
    )
    for r in range(num_seqs):
        num_pages_r = -(-seq_lens[r] // PAGE)
        q_r = queries[cu_q[r] : cu_q[r + 1]]
        keys_r = keys[tables[r, :num_pages_r]]
        expected = np.einsum("psd,td->tps", keys_r, q_r).max(-1)
        got = scores_np[cu_q[r] : cu_q[r + 1], :num_pages_r]
        np.testing.assert_allclose(got, expected, **tol)


_SERVED_CASES = [
    # Last groups of 44, 80 and 1 live pages: partial and full chunks.
    ([8, 8, 3], [300 * PAGE - 8, 207 * PAGE + 5, 7]),
    # A 100-row request over multiple small tiles, and a large request.
    ([100, 8, 200], [290 * PAGE, 128 * PAGE + 3, 40 * PAGE]),
    # A large request in a decode-sized step: the conditional's large path.
    ([8, 150, 8], [200 * PAGE, 60 * PAGE, 3]),
]


@pytest.mark.parametrize(
    "cache_kind,q_lens,ctx_lens",
    [
        ("fp4", *_SERVED_CASES[0]),
        (jnp.float8_e4m3fn, *_SERVED_CASES[1]),
        (jnp.bfloat16, *_SERVED_CASES[2]),
    ],
)
def test_served_page_groups_match_reference(cache_kind, q_lens, ctx_lens):
    """The default kernels at the served page group (128 pages per step),
    paired across cache kinds and batch shapes to stay well under CPU CI limits
    while `test_served_page_groups_match_reference_tpu` covers the full matrix."""
    index_q, cache, keys, seq_lens, tables, cu_q, num_seqs = _served_case(
        q_lens, ctx_lens, cache_kind, len(q_lens) + q_lens[0]
    )
    scores = block_scores(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        interpret=True,
    )
    _assert_served_matches(
        index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, cache_kind
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("cache_kind", [*CACHE_DTYPES, "fp4"])
@pytest.mark.parametrize("q_lens,ctx_lens", _SERVED_CASES)
def test_served_page_groups_match_reference_tpu(cache_kind, q_lens, ctx_lens):
    """Real TPU v7x execution of 3-group DMA ring at served 128-page groups."""
    _require_tpu_v7()
    index_q, cache, keys, seq_lens, tables, cu_q, num_seqs = _served_case(
        q_lens, ctx_lens, cache_kind, len(q_lens) + q_lens[0]
    )
    scores = block_scores(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        interpret=False,
    )
    _assert_served_matches(
        index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, cache_kind
    )


@pytest.mark.parametrize("cache_kind", [jnp.float8_e4m3fn, "fp4"])
def test_transposed_partial_chunks_match_reference(cache_kind, monkeypatch):
    """Transposed decode tiles stop after one chunk or at a partial last
    chunk (`_TAIL_PAGES`), shrunk here to 16-page chunks in 32-page groups:
    last groups of 20 (a 12-page tail), 31 (whole group) and 7 live pages,
    one request over three groups."""
    monkeypatch.setattr(msa_indexer, "_PAGES_PER_CHUNK", 16)
    monkeypatch.setattr(msa_indexer, "_TAIL_PAGES", (12,))
    q_lens, ctx_lens = [8, 8, 8], [52 * PAGE - 8, 31 * PAGE - 8, 70 * PAGE]
    index_q, cache, keys, seq_lens, tables, cu_q, num_seqs = _served_case(
        q_lens, ctx_lens, cache_kind, 7
    )
    scores = block_scores.__wrapped__(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        block_q=msa_indexer._SMALL_TILE_Q_FOLDED,
        small_pages_per_step=32,
        interpret=True,
    )
    _assert_served_matches(
        index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, cache_kind
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("cache_kind", [jnp.float8_e4m3fn, "fp4"])
def test_transposed_partial_chunks_match_reference_tpu(cache_kind):
    """Real TPU v7x execution of 256-page decode groups hitting 80-page (200),
    96-page (220), and full-group + 44-page (300) tails."""
    _require_tpu_v7()
    q_lens = [8, 8, 8]
    ctx_lens = [p * PAGE - 8 for p in (200, 220, 300)]
    index_q, cache, keys, seq_lens, tables, cu_q, num_seqs = _served_case(
        q_lens, ctx_lens, cache_kind, 13
    )
    scores = block_scores(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        folded_tile_q=8,
        small_pages_per_step=256,
        interpret=False,
    )
    _assert_served_matches(
        index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, cache_kind
    )


def test_smem_window_unaligned_block_table_matches_reference():
    """HBM->SMEM block-table windows handle `pages_per_seq` not aligned to
    `_TABLE_ALIGN` (128), including windows crossing a 128-entry boundary."""
    q_lens = [8, 8, 8]
    ctx_lens = [20 * PAGE - 8, 16 * PAGE - 8, 16 * PAGE - 8]
    index_q, cache, keys, seq_lens, tables, cu_q, num_seqs = _served_case(
        q_lens, ctx_lens, "fp4", 23, pages_per_seq=124
    )
    scores = block_scores(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        folded_tile_q=8,
        small_pages_per_step=16,
        interpret=True,
    )
    _assert_served_matches(
        index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, "fp4"
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("pages_per_seq", [300, 512])
def test_smem_window_block_table_matches_reference_tpu(pages_per_seq):
    """Real TPU v7x execution of HBM->SMEM block-table window ring for both
    unaligned (300) and aligned (512) per-sequence table widths."""
    _require_tpu_v7()
    q_lens = [8, 8, 8]
    ctx_lens = [290 * PAGE - 8, 200 * PAGE, 130 * PAGE]
    index_q, cache, keys, seq_lens, tables, cu_q, num_seqs = _served_case(
        q_lens, ctx_lens, "fp4", 29 + pages_per_seq, pages_per_seq=pages_per_seq
    )
    scores = block_scores(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        folded_tile_q=8,
        interpret=False,
    )
    _assert_served_matches(
        index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, "fp4"
    )


def test_uses_defer_gates_wide_fp8_tiles():
    """`defer` enables folded 4-bit and narrow (<= 8 row) fp8 tiles only."""
    fp4_r, fp8_r = PAGE // 8 + 1, PAGE // 4
    assert msa_indexer._uses_defer(True, 8, fp4_r, jnp.uint8, 128)
    assert msa_indexer._uses_defer(True, 32, fp4_r, jnp.uint8, 128)
    assert msa_indexer._uses_defer(True, 8, fp8_r, jnp.float8_e4m3fn, 128)
    assert not msa_indexer._uses_defer(True, 16, fp8_r, jnp.float8_e4m3fn, 128)
    assert not msa_indexer._uses_defer(True, 32, fp8_r, jnp.float8_e4m3fn, 128)
    assert not msa_indexer._uses_defer(False, 8, fp4_r, jnp.uint8, 128)
    assert not msa_indexer._uses_defer(True, 8, fp4_r, jnp.uint8, 32)
    assert not msa_indexer._uses_defer(True, 8, PAGE // 2, jnp.bfloat16, 128)


def _run_deferred_last_chunks(
    cache_kind, tile_q, pages_per_step, *, interpret: bool, seed: int
) -> None:
    q_lens = [8, 8, 8]
    ctx_lens = [p * PAGE - 8 for p in (200, 220, 300)]
    index_q, cache, keys, seq_lens, tables, cu_q, num_seqs = _served_case(
        q_lens, ctx_lens, cache_kind, seed
    )
    scores = block_scores(
        index_q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        folded_tile_q=tile_q,
        small_pages_per_step=pages_per_step,
        interpret=interpret,
    )
    _assert_served_matches(
        index_q, scores, keys, seq_lens, tables, cu_q, num_seqs, cache_kind
    )


@pytest.mark.parametrize("cache_kind", [jnp.float8_e4m3fn, "fp4"])
def test_deferred_last_chunks_match_reference(cache_kind):
    """128-page decode groups defer each step's last chunk (256-page multi-chunk
    tails run on TPU in `test_deferred_last_chunks_match_reference_tpu`)."""
    _run_deferred_last_chunks(cache_kind, 8, 128, interpret=True, seed=11)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "cache_kind,tile_q,pages_per_step",
    [
        ("fp4", 8, 128),
        ("fp4", 32, 256),
        (jnp.float8_e4m3fn, 8, 256),
        (jnp.float8_e4m3fn, 32, 128),
    ],
)
def test_deferred_last_chunks_match_reference_tpu(cache_kind, tile_q, pages_per_step):
    """Real TPU v7x execution of deferred last-chunk maxima (and gated fp8 t32)."""
    _require_tpu_v7()
    _run_deferred_last_chunks(
        cache_kind, tile_q, pages_per_step, interpret=False, seed=31 + tile_q
    )


@pytest.mark.parametrize("kernel", ["v1", "v2", "v3"])
@pytest.mark.parametrize("dtype", CACHE_DTYPES)
def test_lowers_for_tpu(dtype, kernel):
    """Pallas -> Mosaic lowering and verification run without a TPU."""
    tokens, max_seqs, pages_per_seq = 256, 16, 2048
    args = (
        jax.ShapeDtypeStruct((tokens, 1, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct(
            (4096, PAGE // PACKING[dtype], PACKING[dtype], HEAD_DIM), dtype
        ),
        jax.ShapeDtypeStruct((max_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((max_seqs * pages_per_seq,), jnp.int32),
        jax.ShapeDtypeStruct((max_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    tpu7x = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(tpu7x):
        lowered = (
            jax.jit(functools.partial(block_scores, kernel=kernel, large_kernel=kernel))
            .trace(*args)
            .lower(lowering_platforms=("tpu",))
        )
    assert "tpu_custom_call" in lowered.as_text()


@pytest.mark.parametrize("layout", ["folded", "scale_page"])
@pytest.mark.parametrize("kernel", ["v2", "v3"])
@pytest.mark.parametrize(
    "q_lens,ctx_lens,block_q,large_block_q,pages_per_step",
    [([1, 130, 3], [300, 200, 0], 64, 48, 4), ([1, 1], [1000, 5], 128, 512, 2)],
)
def test_fp4_matches_dequantized_reference(
    q_lens, ctx_lens, block_q, large_block_q, pages_per_step, kernel, layout
):
    """4-bit index cache: scores equal rotated queries against the dequantized
    rotated keys. "folded": the scales sit in each page's last word row (the
    served layout); "scale_page": a separate scale page row (NaN elsewhere)."""
    rng = np.random.default_rng(7 + len(q_lens))
    num_seqs = len(q_lens)
    num_real = sum(q_lens)
    num_tokens = num_real + 5
    seq_lens = np.zeros(MAX_SEQS, np.int32)
    seq_lens[:num_seqs] = np.array(ctx_lens) + np.array(q_lens)
    cu_q = np.full(MAX_SEQS + 1, num_real, np.int32)
    cu_q[: num_seqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    tables = np.zeros((MAX_SEQS, PAGES_PER_SEQ), np.int32)
    tables[:num_seqs] = rng.permutation(np.arange(1, NUM_PAGES))[
        : num_seqs * PAGES_PER_SEQ
    ].reshape(num_seqs, PAGES_PER_SEQ)
    raw = rng.standard_normal((NUM_PAGES, PAGE, HEAD_DIM)) * rng.uniform(
        0.1, 5, (1, 1, HEAD_DIM)
    )
    nib, scale = msa_fp4.quantize(msa_fp4.rotate_keys(jnp.asarray(raw, jnp.float32)))
    row = 2
    scale_cache = np.full((NUM_PAGES, 8, msa_fp4.SCALE_LANES), np.nan, np.float32)
    scale_cache[:, row] = np.asarray(scale)
    if layout == "folded":
        cache = msa_fp4.pack_rows(nib, scales=scale)
        scale_kwargs = {}
    else:
        cache = msa_fp4.pack_rows(nib)
        scale_kwargs = dict(scale_cache=jnp.asarray(scale_cache), scale_row=row)
    keys = np.asarray(msa_fp4.dequantize(nib, scale))
    index_q = jnp.asarray(rng.standard_normal((num_tokens, 1, HEAD_DIM))).astype(
        jnp.bfloat16
    )
    q_rot = msa_fp4.rotate_queries(index_q)

    scores = block_scores(
        q_rot,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
        block_q=block_q,
        large_block_q=large_block_q,
        pages_per_step=pages_per_step,
        small_pages_per_step=pages_per_step,
        kernel=kernel,
        large_kernel=kernel,
        interpret=True,
        **scale_kwargs,
    )

    queries = np.asarray(q_rot.astype(jnp.float32))[:, 0]
    scores = np.asarray(scores)[:, 0]
    for r in range(num_seqs):
        num_pages = -(-seq_lens[r] // PAGE)
        for t in range(cu_q[r], cu_q[r + 1]):
            for b in range(num_pages):
                expected = (keys[tables[r, b]] @ queries[t]).max()
                # Folded pages scale the keys in bf16 (msa_indexer.SCALE_KEYS):
                # the scale and the scaled key are each rounded to bf16.
                rtol = 1e-2 if layout == "folded" else 1e-4
                np.testing.assert_allclose(scores[t, b], expected, rtol=rtol, atol=1e-3)


@pytest.mark.parametrize("kernel", ["v2", "v3"])
def test_fp4_folded_lowers_for_tpu(kernel):
    tokens, max_seqs, pages_per_seq = 256, 16, 2048
    args = (
        jax.ShapeDtypeStruct((tokens, 1, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((4096, PAGE // 8 + 1, 4, HEAD_DIM), jnp.uint8),
        jax.ShapeDtypeStruct((max_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((max_seqs * pages_per_seq,), jnp.int32),
        jax.ShapeDtypeStruct((max_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    tpu7x = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    fn = functools.partial(block_scores, kernel=kernel, large_kernel=kernel)
    with use_abstract_mesh(tpu7x):
        lowered = jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",))
    assert "tpu_custom_call" in lowered.as_text()


@pytest.mark.parametrize("kernel", ["v2", "v3"])
def test_fp4_lowers_for_tpu(kernel):
    tokens, max_seqs, pages_per_seq = 256, 16, 2048
    args = (
        jax.ShapeDtypeStruct((tokens, 1, HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct((4096, PAGE // 8, 4, HEAD_DIM), jnp.uint8),
        jax.ShapeDtypeStruct((max_seqs,), jnp.int32),
        jax.ShapeDtypeStruct((max_seqs * pages_per_seq,), jnp.int32),
        jax.ShapeDtypeStruct((max_seqs + 1,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
        jax.ShapeDtypeStruct((4096, 8, 128), jnp.float32),
    )
    tpu7x = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))

    def f(q, cache, seq_lens, tables, cu_q, n, scales):
        return block_scores(
            q,
            cache,
            seq_lens,
            tables,
            cu_q,
            n,
            kernel=kernel,
            large_kernel=kernel,
            scale_cache=scales,
            scale_row=2,
        )

    with use_abstract_mesh(tpu7x):
        lowered = jax.jit(f).trace(*args).lower(lowering_platforms=("tpu",))
    assert "tpu_custom_call" in lowered.as_text()


def _require_tpu_v7() -> None:
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")
    device_kind = jax.devices()[0].device_kind
    match = re.match(r"^TPU[^\d]*(\d+)", device_kind)
    if match is None or int(match.group(1)) < 7:
        pytest.skip(f"Expected TPU v7+, got {device_kind}.")


def _run_fp8_mxu_keys_parity(
    monkeypatch,
    cache_kind,
    folded_tile_q,
    *,
    interpret: bool,
    pages_per_step: int = 4,
    small_pages_per_step: int = 4,
) -> None:
    rng = np.random.default_rng(11)
    q_lens, ctx_lens = [4, 4, 2], [600, 250, 900]
    num_seqs, num_real = len(q_lens), sum(q_lens)
    num_tokens = num_real + 2
    seq_lens = np.zeros(MAX_SEQS, np.int32)
    seq_lens[:num_seqs] = np.array(ctx_lens) + np.array(q_lens)
    cu_q = np.full(MAX_SEQS + 1, num_real, np.int32)
    cu_q[: num_seqs + 1] = np.concatenate([[0], np.cumsum(q_lens)])
    tables = np.zeros((MAX_SEQS, PAGES_PER_SEQ), np.int32)
    tables[:num_seqs] = rng.permutation(np.arange(1, NUM_PAGES))[
        : num_seqs * PAGES_PER_SEQ
    ].reshape(num_seqs, PAGES_PER_SEQ)
    raw = rng.standard_normal((NUM_PAGES, PAGE, HEAD_DIM))
    if cache_kind == "fp4":
        nib, scale = msa_fp4.quantize(
            msa_fp4.rotate_keys(jnp.asarray(raw, jnp.float32))
        )
        cache = msa_fp4.pack_rows(nib, scales=scale)
        q = msa_fp4.rotate_queries(
            jnp.asarray(rng.standard_normal((num_tokens, 1, HEAD_DIM))).astype(
                jnp.bfloat16
            )
        )
    else:
        keys = rounded(raw, cache_kind)
        cache = pack(keys, cache_kind)
        q = jnp.asarray(rng.standard_normal((num_tokens, 1, HEAD_DIM))).astype(
            jnp.bfloat16
        )
    args = (
        q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(tables.reshape(-1)),
        jnp.asarray(cu_q),
        jnp.int32(num_seqs),
    )
    kw = dict(
        block_q=folded_tile_q,
        folded_tile_q=folded_tile_q,
        pages_per_step=pages_per_step,
        small_pages_per_step=small_pages_per_step,
        interpret=interpret,
    )
    assert msa_indexer.FP8_MXU_KEYS
    out = {}
    for fp8 in (False, True):
        monkeypatch.setattr(msa_indexer, "FP8_MXU_KEYS", fp8)
        fn = functools.partial(block_scores.__wrapped__, **kw)
        res = fn(*args) if interpret else jax.jit(fn)(*args)
        out[fp8] = np.asarray(res)[:, 0]
    for r in range(num_seqs):
        live = -(-seq_lens[r] // PAGE)
        rows = slice(cu_q[r], cu_q[r + 1])
        np.testing.assert_array_equal(out[True][rows, :live], out[False][rows, :live])


@pytest.mark.parametrize("cache_kind", ["fp4", jnp.float8_e4m3fn])
@pytest.mark.parametrize("folded_tile_q", [8, 16])
def test_fp8_mxu_keys_match_bf16_keys(monkeypatch, cache_kind, folded_tile_q):
    """`FP8_MXU_KEYS`: transposed 4-bit and fp8 decode scoring with fp8 MXU
    keys (the default) gives the same scores as feeding keys as bf16."""
    _run_fp8_mxu_keys_parity(monkeypatch, cache_kind, folded_tile_q, interpret=True)


@pytest.mark.tpu_test
@pytest.mark.parametrize("cache_kind", ["fp4", jnp.float8_e4m3fn])
@pytest.mark.parametrize("folded_tile_q", [8, 16])
def test_fp8_mxu_keys_match_bf16_keys_tpu(monkeypatch, cache_kind, folded_tile_q):
    """Real TPU v7x parity: fp8 MXU keys + select-tree maxima match bf16 keys."""
    _require_tpu_v7()
    _run_fp8_mxu_keys_parity(
        monkeypatch,
        cache_kind,
        folded_tile_q,
        interpret=False,
        pages_per_step=32,
        small_pages_per_step=128,
    )
