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
"""Tests for Deepseek V4 StreamIndex Top-K kernel."""

import functools
from typing import Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
import pytest

# `convert_cache_to_seq_along_lane` is not re-exported by the package's
# `__init__`, and the package attribute `streamindex_topk` is the jitted
# function rather than the submodule, so it is imported by name here.
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    KVLayout,
    streamindex_topk,
)
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk import (
    convert_cache_to_seq_along_lane,
)


# =====================================================================
# Helper functions from the compressor implementation
# =====================================================================
def _to_byte_lane(x: jax.Array) -> jax.Array:
    """Reinterpret each element of ``x``'s trailing dim as raw bytes."""
    b = jax.lax.bitcast_convert_type(x, jnp.uint8)
    if b.ndim > x.ndim:
        b = b.reshape(*x.shape[:-1], -1)
    return b


def quantize_fp8_ue8m0(x: jax.Array, block_size: int):
    """Block fp8 quantization with UE8M0 (power-of-two) block scales."""
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    *lead, dim = x.shape
    blocked = x.reshape(*lead, dim // block_size, block_size)
    amax = jnp.clip(jnp.max(jnp.abs(blocked), axis=-1, keepdims=True), 1e-4, None)
    scale = jnp.exp2(jnp.ceil(jnp.log2(amax / fp8_max)))
    q = (blocked * (1.0 / scale)).astype(jnp.float8_e4m3fn).reshape(x.shape)
    scale = jnp.squeeze(scale, -1).astype(jnp.float8_e8m0fnu)
    return q, scale


# =====================================================================

pytestmark = [
    pytest.mark.tpu_test,
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
]


@overload
def streamindex_topk_ref(
    q,
    weights,
    kv,
    block_table,
    T_list,
    S_list,
    cu_q_lens,
    k,
    comp_ratio,
    H_I,
    H_KV,
    return_scores: Literal[False] = False,
) -> np.ndarray: ...


@overload
def streamindex_topk_ref(
    q,
    weights,
    kv,
    block_table,
    T_list,
    S_list,
    cu_q_lens,
    k,
    comp_ratio,
    H_I,
    H_KV,
    return_scores: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def streamindex_topk_ref(
    q,
    weights,
    kv,
    block_table,
    T_list,
    S_list,
    cu_q_lens,
    k,
    comp_ratio,
    H_I,
    H_KV,
    return_scores: bool = False,
):
    """Naive NumPy reference implementation for StreamIndex Top-K."""
    num_tokens = q.shape[0]
    expected_topk = np.full((num_tokens, k), -1, dtype=np.int32)
    expected_scores = (
        np.full((num_tokens, k), -np.inf, dtype=np.float32) if return_scores else None
    )
    B = len(T_list)

    for b in range(B):
        T_seq = T_list[b]
        S_total = S_list[b]
        q_start = cu_q_lens[b]

        if T_seq == 0:
            continue

        S_valid = S_total // comp_ratio
        seq_blocks = block_table[b]
        seq_kv = np.concatenate([kv[p] for p in seq_blocks], axis=0)

        naive_scores = np.full((T_seq, max(S_valid, k)), -np.inf, dtype=np.float32)

        for t_idx in range(T_seq):
            global_t = q_start + t_idx
            q_abs_pos = (S_total - T_seq) + t_idx

            for s_idx in range(S_valid):
                # Group s_idx is complete once its last token, at position
                # (s_idx + 1) * comp_ratio - 1, is at or before the query.
                if (s_idx + 1) * comp_ratio > q_abs_pos + 1:
                    continue

                score = 0.0
                for h in range(H_I):
                    h_kv = h // (H_I // H_KV)
                    inner = np.dot(q[global_t, h], seq_kv[s_idx, h_kv])
                    score += max(0.0, inner) * weights[global_t, h]

                naive_scores[t_idx, s_idx] = score

        seq_expected = np.argsort(-naive_scores, axis=-1)[:, :k]

        for t_idx in range(T_seq):
            for i in range(k):
                idx = seq_expected[t_idx, i]
                score = naive_scores[t_idx, idx]
                if score == -np.inf:
                    expected_topk[q_start + t_idx, i] = -1
                else:
                    expected_topk[q_start + t_idx, i] = idx
                    if expected_scores is not None:
                        expected_scores[q_start + t_idx, i] = score

    if expected_scores is not None:
        return expected_topk, expected_scores
    return expected_topk


@pytest.mark.parametrize(
    "B, num_tokens, page_size, max_blocks, H_I, H_KV, D, k, compression_ratio,"
    " bq_sz, bkv_p, seq_lens_list, cu_q_lens_list",
    [
        # Small standard case
        (2, 6, 16, 8, 4, 1, 64, 512, 2, 32, 8, [4, 6], [0, 3, 6]),
        # # Single token batch (Decode Phase)
        (1, 1, 16, 4, 2, 1, 32, 512, 1, 16, 8, [10], [0, 1]),
        # Large batch, multiple tokens per sequence (Prefill Phase)
        (
            4,
            20,
            32,
            16,
            8,
            1,
            128,
            512,
            4,
            64,
            4,
            [10, 20, 30, 40],
            [0, 5, 10, 15, 20],
        ),
        # Odd chunk sizes
        (2, 5, 8, 6, 4, 1, 16, 512, 1, 16, 16, [8, 12], [0, 2, 5]),
        # Single head for KV but multiple heads for Queries (MQA/GQA pattern)
        (2, 10, 16, 8, 8, 1, 64, 512, 2, 32, 8, [16, 24], [0, 4, 10]),
        # # High D, High K
        (1, 8, 16, 4, 2, 1, 256, 512, 1, 32, 8, [60], [0, 8]),
        # Mixed batch: sequence 0 has 1 token (decode), sequence 1 has 5 tokens
        # (prefill)
        (2, 6, 16, 8, 4, 1, 64, 512, 2, 32, 8, [4, 6], [0, 1, 6]),
    ],
)
def test_streamindex_topk_shape(
    B,
    num_tokens,
    page_size,
    max_blocks,
    H_I,
    H_KV,
    D,
    k,
    compression_ratio,
    bq_sz,
    bkv_p,
    seq_lens_list,
    cu_q_lens_list,
):
    """Tests the shape and basic execution bounds of streamindex_topk."""
    _ = H_KV
    print(f"\n{'-' * 60}")
    print(f"SHAPE TEST: B={B}, Tokens={num_tokens}, k={k}")
    print(f"{'-' * 60}")

    query_projection = jnp.zeros((num_tokens, H_I, D), dtype=jnp.float32)
    indexer_weights = jnp.zeros((num_tokens, H_I), dtype=jnp.float32)

    num_pages = max_blocks * B
    q_lkv_dim = ((D + 127) // 128) * 128
    record_width = q_lkv_dim + (q_lkv_dim // 128)
    width = ((record_width + 127) // 128) * 128
    kv_cache = jnp.zeros((num_pages, page_size // 4, 4, width), dtype=jnp.uint8)

    block_table = jnp.zeros((B, max_blocks), dtype=jnp.int32)
    page_indices = block_table.flatten()
    cu_q_lens = jnp.array(cu_q_lens_list, dtype=jnp.int32)

    print("Inputs:")
    print(f"  - query_projection: {query_projection.shape}")
    print(f"  - kv_cache:         {kv_cache.shape}")
    print(f"  - seq_lens:         {seq_lens_list}")
    print(f"  - cu_q_lens:        {cu_q_lens_list}")

    # Count number of decode sequences (T == 1) at the beginning of the batch
    num_decodes = 0
    while (
        num_decodes < B
        and (cu_q_lens_list[num_decodes + 1] - cu_q_lens_list[num_decodes]) == 1
    ):
        num_decodes += 1
    distribution = (num_decodes, num_decodes, B)
    expected_shape = (num_tokens, k)

    seq_lens = jnp.array(seq_lens_list, dtype=jnp.int32)

    out_shape_idxs = jax.eval_shape(
        streamindex_topk,
        query_projection,
        indexer_weights,
        kv_cache,
        seq_lens,
        page_indices,
        cu_q_lens,
        distribution,
        k=k,
        compression_ratio=compression_ratio,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=bq_sz,
    )

    print("\nOutputs:")
    print(f"  - Expected shape: {expected_shape}, dtype: int32")
    print(f"  - Actual shape:   {out_shape_idxs.shape}, dtype: {out_shape_idxs.dtype}")

    assert out_shape_idxs.shape == expected_shape
    assert out_shape_idxs.dtype == jnp.int32
    print("Result: PASS")


@pytest.mark.parametrize(
    "B, T_list, S_list, page_size, H_I, H_KV, D, k, comp_ratio, bq_sz, bkv_p,"
    " block_table_list",
    [
        # 0. Single sequence, single page (page_indices shape (1,))
        (1, [1], [8], 8, 4, 1, 16, 1024, 1, 1, 16, [[0]]),
        # 1. Single sequence, highly fragmented block table
        (1, [4], [16], 8, 4, 1, 16, 1024, 2, 8, 16, [[2, 0]]),
        # 2. Batched Decode (T=1, B=2)
        (2, [1, 1], [12, 16], 8, 4, 1, 16, 1024, 1, 8, 16, [[1, 3], [0, 2]]),
        # 3. High GQA (8 Query Heads, 2 KV Heads)
        (1, [6], [20], 4, 8, 1, 16, 1024, 1, 8, 32, [[4, 1, 3, 0, 2]]),
        # 4. Multi-Batch Prefill with variable query/sequence lengths
        (2, [5, 3], [16, 16], 8, 4, 1, 16, 1024, 1, 8, 16, [[3, 1], [2, 4]]),
        # 5. Dummy sequences / Padding (B=3, but sequence 1 has 0 tokens)
        (
            3,
            [2, 0, 3],
            [16, 0, 8],
            8,
            4,
            1,
            16,
            1024,
            1,
            8,
            16,
            [[1, 2], [0, 0], [4, 3]],
        ),
        # 6. Mixed batch: sequence 0 has 1 token, sequence 1 has 5 tokens
        (2, [1, 5], [12, 16], 8, 4, 1, 16, 1024, 2, 8, 16, [[1, 3], [2, 0]]),
        (
            1,
            [4],
            [384],
            16,
            4,
            1,
            16,
            1024,
            1,
            8,
            8,
            [
                [
                    13,
                    2,
                    21,
                    7,
                    0,
                    18,
                    5,
                    11,
                    23,
                    1,
                    9,
                    16,
                    3,
                    20,
                    6,
                    14,
                    22,
                    4,
                    10,
                    17,
                    8,
                    15,
                    19,
                    12,
                ]
            ],
        ),
    ],
)
def test_streamindex_topk_numerical_correctness(
    B,
    T_list,
    S_list,
    page_size,
    H_I,
    H_KV,
    D,
    k,
    comp_ratio,
    bq_sz,
    bkv_p,
    block_table_list,
):
    """Executes randomized input data against a naive NumPy ground truth."""
    print(f"\n{'=' * 60}")
    print(f"BATCHED NUMERICAL TEST (B={B})")
    print(f"{'=' * 60}")

    np.random.seed(42)

    # 1. Setup Random Tensors
    num_tokens = sum(T_list)
    q = np.random.randn(num_tokens, H_I, D).astype(np.float32)
    weights = np.random.uniform(-1.5, 1.5, size=(num_tokens, H_I)).astype(np.float32)

    # Create a unified physical KV Cache pool large enough for all block indices
    max_physical_page = np.max(block_table_list)
    float32_kv = np.random.randn(max_physical_page + 1, page_size, H_KV, D).astype(
        np.float32
    )

    # Pack cache using compressor's quantize_fp8_ue8m0 and _to_byte_lane
    q_lkv_dim = ((D + 127) // 128) * 128
    record_width = q_lkv_dim + (q_lkv_dim // 128)
    width = ((record_width + 127) // 128) * 128

    cache_kv = np.zeros(
        (max_physical_page + 1, page_size // 4, 4, width), dtype=np.uint8
    )
    dequantized_kv = np.zeros_like(float32_kv)

    for p in range(max_physical_page + 1):
        for s in range(page_size):
            for h in range(H_KV):
                row_kv = float32_kv[p, s, h]
                # Quantize using D as block size (each head query key has dimension D)
                q_jax, scale_jax = quantize_fp8_ue8m0(jnp.array(row_kv), D)
                q_bytes = np.array(_to_byte_lane(q_jax))
                scale_bytes = np.array(_to_byte_lane(scale_jax))
                dq = np.array(q_jax).astype(np.float32)
                dequantized_kv[p, s, h] = dq * float(scale_jax[0])
                record = np.concatenate([q_bytes, scale_bytes], axis=-1)
                record = np.pad(record, (0, width - record.shape[-1]))

                w_idx = s // 4
                lane_idx = s % 4
                cache_kv[p, w_idx, lane_idx] = record

    block_table = np.array(block_table_list, dtype=np.int32)
    page_indices = block_table.flatten()
    seq_lens = np.array(S_list, dtype=np.int32)
    cu_q_lens = np.concatenate([[0], np.cumsum(T_list)]).astype(np.int32)

    print("Configuration:")
    print(f"  - Tokens total: {num_tokens}, Sequences(B): {B}, K: {k}")
    print(f"  - GQA: {H_I} Query Heads -> {H_KV} KV Heads")
    print(f"  - Compression Ratio: {comp_ratio}")

    print("\nInputs Generated:")
    print(f"  - Query Tensor: {q.shape}")
    print(f"  - KV Cache:     {cache_kv.shape}")
    print(f"  - Block Table:  {block_table.tolist()}")

    # =====================================================================
    # 2. NAIVE COMPUTATION (The Ground Truth)
    # =====================================================================
    print("\n[1/3] Computing exact ground-truth using naive NumPy loops...")
    expected_topk = streamindex_topk_ref(
        q=q,
        weights=weights,
        kv=dequantized_kv,
        block_table=block_table,
        T_list=T_list,
        S_list=S_list,
        cu_q_lens=cu_q_lens,
        k=k,
        comp_ratio=comp_ratio,
        H_I=H_I,
        H_KV=H_KV,
    )

    print("\nGROUND TRUTH (Naive NumPy):")
    print(expected_topk)

    # =====================================================================
    # 3. Pallas KERNEL COMPUTATION
    # =====================================================================
    print("\n[2/3] Executing optimized JAX Kernel (streamindex_pallas_topk)...")
    # Count number of decode sequences (T == 1) at the beginning of the batch
    num_decodes = 0
    while num_decodes < B and T_list[num_decodes] == 1:
        num_decodes += 1
    distribution = (num_decodes, num_decodes, B)

    actual_topk = streamindex_topk(
        q=jnp.array(q),
        indexer_weights=jnp.array(weights),
        cache_kv=jnp.array(cache_kv),
        seq_lens=jnp.array(seq_lens),
        page_indices=jnp.array(page_indices),
        cu_q_lens=jnp.array(cu_q_lens),
        distribution=distribution,
        k=k,
        compression_ratio=comp_ratio,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=bq_sz,
    )

    actual_topk_np = np.array(actual_topk)

    print("\nACTUAL OUTPUT (JAX/XLA Kernel):")
    print(actual_topk_np)

    # =====================================================================
    # 4. VERIFY
    # =====================================================================
    print("\n[3/3] Verifying absolute correctness...")
    np.testing.assert_array_equal(
        np.sort(actual_topk_np, axis=-1),
        np.sort(expected_topk, axis=-1),
        err_msg="JAX Pallas Kernel Top-K math did not match Naive Ground Truth",
    )
    print(
        "MATCH VERIFIED! JAX kernel handles batches, fragmentation, and dummy"
        " padding.\n"
    )


def test_streamindex_topk_quantized():
    """Verifies correctness of streamindex_topk on FP8 packed cache."""
    np.random.seed(42)

    T_seq = 4
    S_seq = 2048
    page_size = 16
    H_I = 2
    H_KV = 1
    D = 128
    k = 512
    comp_ratio = 4
    bkv_p = 8  # page_size * bkv_p = 128 (TPU DMA contract of the scores kernel)
    bq_sz = 1

    q = np.random.randn(T_seq, H_I, D).astype(np.float32)
    weights = np.random.uniform(0.5, 1.5, size=(T_seq, H_I)).astype(np.float32)

    S_valid = S_seq // comp_ratio
    # We need enough pages to hold S_valid compressed tokens.
    num_pages = (S_valid + page_size - 1) // page_size
    float32_kv = np.random.randn(num_pages, page_size, H_KV, D).astype(np.float32)

    # Pack cache using compressor's quantize_fp8_ue8m0 and _to_byte_lane
    width = 256
    cache_kv = np.zeros((num_pages, page_size // 4, 4, width), dtype=np.uint8)

    # Dequantized KV for naive ground truth
    dequantized_kv = np.zeros_like(float32_kv)

    for p in range(num_pages):
        for s in range(page_size):
            for h_kv in range(H_KV):
                row_kv = float32_kv[p, s, h_kv]

                # Quantize using compressor helper
                # block_size = 128 since we want 1 scale factor for D=128
                q_jax, scale_jax = quantize_fp8_ue8m0(jnp.array(row_kv), 128)

                # Convert to bytes
                q_bytes = np.array(_to_byte_lane(q_jax))
                scale_bytes = np.array(_to_byte_lane(scale_jax))

                # Store dequantized version exactly as hardware sees it for accurate
                # validation
                dq = np.array(q_jax).astype(np.float32)
                dequantized_kv[p, s, h_kv] = dq * float(scale_jax[0])

                record = np.concatenate([q_bytes, scale_bytes], axis=-1)
                record = np.pad(record, (0, width - record.shape[-1]))

                w_idx = s // 4
                lane_idx = s % 4
                cache_kv[p, w_idx, lane_idx] = record

    # Compute expected top-k using exact dequantized keys. The queries are the
    # last T_seq tokens, so only the last one completes the final group.
    expected_topk = streamindex_topk_ref(
        q,
        weights,
        dequantized_kv,
        [list(range(num_pages))],
        [T_seq],
        [S_seq],
        [0, T_seq],
        k,
        comp_ratio,
        H_I,
        H_KV,
    )

    # Pallas parameters
    actual_topk = streamindex_topk(
        q=jnp.array(q),
        indexer_weights=jnp.array(weights),
        cache_kv=jnp.array(cache_kv),
        seq_lens=jnp.array([S_seq], dtype=jnp.int32),
        page_indices=jnp.arange(num_pages, dtype=jnp.int32),
        cu_q_lens=jnp.array([0, T_seq], dtype=jnp.int32),
        distribution=jnp.array([0, 0, 1], dtype=jnp.int32),
        k=k,
        compression_ratio=comp_ratio,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=bq_sz,
    )

    actual_topk_np = np.array(actual_topk)

    np.testing.assert_array_equal(
        np.sort(actual_topk_np, axis=-1),
        np.sort(expected_topk, axis=-1),
    )


# =====================================================================
# Early exit
# =====================================================================
# `enable_early_exit=True` must change cost, never the answer. Once a
# sequence's compressed length is <= k, top-k selects every visible position,
# so the scores decide nothing and the scoring kernel can be skipped outright.
# The guard is batch-wide, so the tests below pin both halves of that: the
# shortcut agrees with the scoring path when the whole batch is short, and is
# inert the moment any single sequence is not.

# `page_size * bkv_p` is 128, the TPU DMA contract of the scores kernel.
_EE_PAGE_SIZE = 128
_EE_PAGES_PER_SEQ = 32
_EE_BKV_P = 1
_EE_BQ_SZ = 4
_EE_H_I = 4
_EE_D = 128


def _ee_pack_cache(keys):
    """fp8-quantize ``[num_pages, page_size, D]`` keys into the uint8 cache.

    Same record layout the tests above build row by row -- ``[fp8 x D | one
    e8m0 scale byte | pad]`` rounded up to a 128-lane group, addressed as
    ``[page, slot // 4, slot % 4, width]`` -- just quantized in one shot.
    """
    num_pages, page_size, head_dim = keys.shape
    fp8, scale = quantize_fp8_ue8m0(jnp.asarray(keys), head_dim)
    record = jnp.concatenate([_to_byte_lane(fp8), _to_byte_lane(scale)], axis=-1)
    width = -(-record.shape[-1] // 128) * 128
    record = jnp.pad(record, ((0, 0), (0, 0), (0, width - record.shape[-1])))
    return np.asarray(record).reshape(num_pages, page_size // 4, 4, width)


def _ee_inputs(q_lens, seq_lens, seed):
    """One kernel invocation's inputs.

    Every sequence gets a shuffled, disjoint set of physical pages so a bug in
    the page walk cannot hide behind sequential layout.
    """
    rng = np.random.default_rng(seed)
    num_seqs = len(q_lens)
    num_tokens = int(sum(q_lens))
    num_pages = num_seqs * _EE_PAGES_PER_SEQ

    block_table = (
        rng.permutation(num_pages).astype(np.int32).reshape(num_seqs, _EE_PAGES_PER_SEQ)
    )
    keys = rng.standard_normal((num_pages, _EE_PAGE_SIZE, _EE_D), dtype=np.float32)

    # `distribution` requires the decode-only sequences to lead the batch.
    num_decodes = 0
    while num_decodes < num_seqs and q_lens[num_decodes] == 1:
        num_decodes += 1

    return {
        "q": rng.standard_normal((num_tokens, _EE_H_I, _EE_D), dtype=np.float32),
        "indexer_weights": rng.uniform(0.25, 1.75, (num_tokens, _EE_H_I)).astype(
            np.float32
        ),
        "cache_kv": _ee_pack_cache(keys),
        "seq_lens": np.asarray(seq_lens, np.int32),
        "page_indices": block_table.reshape(-1),
        "cu_q_lens": np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32),
        "distribution": np.array([num_decodes, num_decodes, num_seqs], np.int32),
    }


def _ee_both_paths(q_lens, seq_lens, k, seed=11, compression_ratio=1):
    """Run the same batch with the flag off and on."""
    inputs = _ee_inputs(q_lens, seq_lens, seed)

    def run(enable_early_exit):
        return np.asarray(
            streamindex_topk(
                **{name: jnp.asarray(value) for name, value in inputs.items()},
                k=k,
                compression_ratio=compression_ratio,
                num_kv_pages_per_block=_EE_BKV_P,
                num_queries_per_block=_EE_BQ_SZ,
                enable_early_exit=enable_early_exit,
            )
        )

    return run(False), run(True)


def _ee_visible_counts(q_lens, seq_lens, compression_ratio=1):
    """Causally visible compressed positions per query token.

    The queries are the tail of their sequence, so query ``i`` of a sequence of
    length ``S`` sits at absolute position ``p = S - q_len + i`` and sees the
    ``(p + 1) // compression_ratio`` groups complete at or before it.
    """
    counts = []
    for q_len, seq_len in zip(q_lens, seq_lens):
        counts.extend(
            (seq_len - q_len + i + 1) // compression_ratio for i in range(q_len)
        )
    return counts


def _ee_assert_same_selection(early, baseline):
    """Both paths must select the same positions, in whatever order.

    The scoring path emits winners in ``approx_max_k`` order and the early-exit
    path in increasing KV position. Order is deliberately unspecified, so
    comparing the raw rows would assert something the kernel never promised --
    compare the selected sets.
    """
    assert early.shape == baseline.shape, (early.shape, baseline.shape)
    for token, (row_e, row_b) in enumerate(zip(early, baseline)):
        kept_e = np.sort(row_e[row_e >= 0])
        kept_b = np.sort(row_b[row_b >= 0])
        np.testing.assert_array_equal(
            kept_e,
            kept_b,
            f"token {token}: early exit selected a different "
            "set of positions than the scoring path",
        )
        assert np.all(row_e[len(kept_e) :] < 0), (
            f"token {token}: -1 padding is not a suffix: {row_e}"
        )


def _ee_assert_every_visible_position(actual, q_lens, seq_lens, k, compression_ratio=1):
    """With the whole batch under k the answer is exact, not a ranking.

    Every visible position wins, so the expected index set is closed-form and
    the check does not depend on score arithmetic at all.
    """
    counts = _ee_visible_counts(q_lens, seq_lens, compression_ratio)
    for token, n_visible in enumerate(counts):
        assert n_visible <= k, "test setup: sequence is not short"
        row = actual[token]
        np.testing.assert_array_equal(
            np.sort(row[row >= 0]),
            np.arange(n_visible),
            f"token {token}: not every visible position was reported",
        )
        assert np.all(row[n_visible:] < 0), (
            f"token {token}: -1 padding is not a suffix: {row}"
        )


def _ee_assert_full_rows(actual, q_lens, seq_lens, k):
    """Cheap sanity for the long-sequence cases.

    Correctness of the scoring path itself is what the tests above cover; here
    the claim under test is that the flag is inert, so this only rules out
    gross breakage.
    """
    counts = _ee_visible_counts(q_lens, seq_lens)
    limits = []
    for q_len, seq_len in zip(q_lens, seq_lens):
        limits.extend([seq_len] * q_len)
    for token, (n_visible, limit) in enumerate(zip(counts, limits)):
        assert n_visible > k, "test setup: sequence is not long"
        row = actual[token]
        assert np.all(row >= 0), f"token {token}: padded a full-length row"
        assert row.max() < limit, (
            f"token {token}: index {row.max()} past seq_len {limit}"
        )


def test_streamindex_topk_early_exit_all_short():
    """Whole batch under k: the global fast path answers on its own."""
    q_lens, seq_lens, k = (1, 1, 1), (64, 96, 128), 512
    baseline, early = _ee_both_paths(q_lens, seq_lens, k)

    _ee_assert_every_visible_position(early, q_lens, seq_lens, k)
    _ee_assert_same_selection(early, baseline)


def test_streamindex_topk_early_exit_no_short_is_inert():
    """Every sequence over k: nothing is skipped, so nothing may change.

    Here the flag must be inert, which is a stronger claim than agreeing as
    sets -- no row took the shortcut, so the rows are bit-identical.
    """
    q_lens, seq_lens, k = (1, 1, 4), (2048, 3072, 4096), 128
    baseline, early = _ee_both_paths(q_lens, seq_lens, k)

    _ee_assert_full_rows(early, q_lens, seq_lens, k)
    np.testing.assert_array_equal(early, baseline)


def test_streamindex_topk_early_exit_is_batch_wide():
    """The guard is batch-wide, not per sequence.

    Two short decodes alongside one long prefill: `jnp.max(seq_lens)` is over
    k, so every token goes back through the scoring kernel including the short
    ones, and the flag must be bit-for-bit inert.
    """
    q_lens, seq_lens, k = (1, 1, 4), (64, 96, 4096), 512
    baseline, early = _ee_both_paths(q_lens, seq_lens, k)

    np.testing.assert_array_equal(early, baseline)


def test_streamindex_topk_early_exit_keeps_causal_mask():
    """The shortcut is still causal: a prefill token sees only its past.

    The whole sequence fits in k, so a bug that returned `[0, k)` instead of
    `[0, position]` would still look plausible -- this is what catches it.
    """
    q_lens, seq_lens, k = (4,), (64,), 256
    _, early = _ee_both_paths(q_lens, seq_lens, k)

    _ee_assert_every_visible_position(early, q_lens, seq_lens, k)
    # Four query tokens at the tail of a 64-long sequence sit at absolute
    # positions 60..63, so they keep 61..64 positions respectively.
    kept = [int(np.count_nonzero(row >= 0)) for row in early]
    assert kept == [61, 62, 63, 64], kept


def test_streamindex_topk_sees_only_complete_groups():
    """A token never selects a group that a later token of its forward completes.

    At ratio 4, sequence 0's queries sit at positions 62..65: 63 completes
    group 15 (positions 60..63), so 62 must stop at 15 groups while 63 sees 16.
    Sequence 1's queries sit at 0..3 and only 3 completes group 0, so the first
    three rows are empty although the cache already holds that group. Both the
    scoring path and the early-exit shortcut must agree.
    """
    q_lens, seq_lens, k = (4, 4), (66, 4), 256
    baseline, early = _ee_both_paths(q_lens, seq_lens, k, compression_ratio=4)

    counts = _ee_visible_counts(q_lens, seq_lens, compression_ratio=4)
    assert counts == [15, 16, 16, 16, 0, 0, 0, 1], counts
    for actual in (baseline, early):
        _ee_assert_every_visible_position(
            actual, q_lens, seq_lens, k, compression_ratio=4
        )
    _ee_assert_same_selection(early, baseline)


def test_pallas_smem_oom_when_unclamped(monkeypatch):
    """Verifies that Pallas compilation of _scores_kernel fails with SMEM OOM"""
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import metadata

    orig_compute_metadata = metadata.compute_metadata

    def _mock_compute_metadata(*args, **kwargs):
        res = orig_compute_metadata(*args, **kwargs)
        # Return metadata arrays of length 100,000.
        # In Pallas, 100,000 steps require ~2.4 MB of SMEM.
        return metadata.MetadataRef.create(
            num_steps=res.num_steps,
            batch_tile_idx=jnp.zeros((100000,), dtype=jnp.int32),
            bq_idx=jnp.zeros((100000,), dtype=jnp.int32),
            bkv_idx=jnp.zeros((100000,), dtype=jnp.int32),
            local_kv_lens=res.local_kv_lens,
        )

    monkeypatch.setattr(metadata, "compute_metadata", _mock_compute_metadata)

    num_seqs = 32
    seq_len = 128
    num_pages_per_seq = seq_len // 128
    total_pages = num_seqs * num_pages_per_seq
    head_dim = 128
    width = 256

    q = jnp.zeros((num_seqs * seq_len, 1, head_dim), dtype=jnp.float32)
    weights = jnp.ones((num_seqs * seq_len, 1), dtype=jnp.float32)
    cache_kv = jnp.zeros((total_pages, 32, 4, width), dtype=np.uint8)
    seq_lens = jnp.full((num_seqs,), seq_len, dtype=jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32)
    cu_q_lens = jnp.arange(0, (num_seqs + 1) * seq_len, seq_len, dtype=jnp.int32)
    distribution = jnp.array([0, 0, num_seqs], dtype=jnp.int32)

    with pytest.raises(Exception) as exc_info:
        streamindex_topk(
            q=q,
            indexer_weights=weights,
            cache_kv=cache_kv,
            seq_lens=seq_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            k=512,
            compression_ratio=1,
            num_kv_pages_per_block=1,
            num_queries_per_block=1,
        )
    err_str = str(exc_info.value).lower()
    assert "smem" in err_str, f"Expected SMEM OOM error, got: {exc_info.value}"


def test_streamindex_topk_buffer_count():
    """Verifies configurable buffer_count parameter behavior."""
    B = 2
    T = 4
    S = 16
    page_size = 128
    H_I = 4
    D = 16
    k = 16
    comp_ratio = 1
    bq_sz = 8
    bkv_p = 2

    total_tokens = B * T
    max_blocks = 2
    num_pages = max_blocks * B
    q_lkv_dim = ((D + 127) // 128) * 128
    record_width = q_lkv_dim + (q_lkv_dim // 128)
    width = ((record_width + 127) // 128) * 128

    rng = np.random.default_rng(42)
    q = jnp.array(rng.standard_normal((total_tokens, H_I, D)), dtype=jnp.float32)
    weights = jnp.array(rng.standard_normal((total_tokens, H_I)), dtype=jnp.float32)
    cache_kv = jnp.zeros((num_pages, page_size // 4, 4, width), dtype=jnp.uint8)
    seq_lens = jnp.array([S] * B, dtype=jnp.int32)
    page_indices = jnp.arange(num_pages, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, T, 2 * T], dtype=jnp.int32)
    distribution = jnp.array([0, 0, B], dtype=jnp.int32)

    # 1. Custom integer buffer_count
    topk_int = streamindex_topk(
        q=q,
        indexer_weights=weights,
        cache_kv=cache_kv,
        seq_lens=seq_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        k=k,
        compression_ratio=comp_ratio,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=bq_sz,
        buffer_count=2,
    )
    assert topk_int.shape == (total_tokens, k)

    # 2. Custom tuple buffer_count
    topk_tuple = streamindex_topk(
        q=q,
        indexer_weights=weights,
        cache_kv=cache_kv,
        seq_lens=seq_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        k=k,
        compression_ratio=comp_ratio,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=bq_sz,
        buffer_count=(2, 2, 2),
    )
    assert topk_tuple.shape == (total_tokens, k)
    np.testing.assert_array_equal(np.array(topk_int), np.array(topk_tuple))

    # 3. Invalid buffer_count length raises ValueError
    with pytest.raises(ValueError, match="buffer_count must be a 3-tuple"):
        streamindex_topk(
            q=q,
            indexer_weights=weights,
            cache_kv=cache_kv,
            seq_lens=seq_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            k=k,
            compression_ratio=comp_ratio,
            num_kv_pages_per_block=bkv_p,
            num_queries_per_block=bq_sz,
            buffer_count=(2, 2),
        )


def test_streamindex_topk_return_scores_and_validation():
    q_dtype = jnp.float8_e4m3fn
    kv_dtype = jnp.uint8
    b = 2
    t = 4
    s = 128
    total_tokens = b * t
    h_i = 4
    d_i = 128
    k = 16
    comp_ratio = 1
    page_size = 64
    bkv_p = 2
    bq_sz = 4
    width = 256

    num_pages = b * (s // page_size)
    q = jnp.ones((total_tokens, h_i, d_i), dtype=q_dtype)
    weights = jnp.ones((total_tokens, h_i), dtype=jnp.float32)
    cache_kv = jnp.zeros((num_pages, page_size // 4, 4, width), dtype=kv_dtype)
    seq_lens = jnp.array([s] * b, dtype=jnp.int32)
    page_indices = jnp.arange(num_pages, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, t, 2 * t], dtype=jnp.int32)
    distribution = jnp.array([0, 0, b], dtype=jnp.int32)

    # 1. return_scores=True
    idxs, scores = streamindex_topk(
        q=q,
        indexer_weights=weights,
        cache_kv=cache_kv,
        seq_lens=seq_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        k=k,
        compression_ratio=comp_ratio,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=bq_sz,
        return_scores=True,
    )
    assert idxs.shape == (total_tokens, k)
    assert scores.shape == (total_tokens, k)

    # 2. cp_size < 1 raises ValueError
    with pytest.raises(ValueError, match="cp_size must be >= 1"):
        streamindex_topk(
            q=q,
            indexer_weights=weights,
            cache_kv=cache_kv,
            seq_lens=seq_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            k=k,
            compression_ratio=comp_ratio,
            num_kv_pages_per_block=bkv_p,
            num_queries_per_block=bq_sz,
            cp_size=0,
        )

    # 3. interleave_size not multiple of compression_ratio
    with pytest.raises(ValueError, match="must be a multiple of compression_ratio"):
        streamindex_topk(
            q=q,
            indexer_weights=weights,
            cache_kv=cache_kv,
            seq_lens=seq_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            k=k,
            compression_ratio=2,
            num_kv_pages_per_block=bkv_p,
            num_queries_per_block=bq_sz,
            cp_size=2,
            interleave_size=3,
        )

    # 4. enable_early_exit with cp_size > 1
    with pytest.raises(
        NotImplementedError,
        match="enable_early_exit is not supported with cp_size > 1",
    ):
        streamindex_topk(
            q=q,
            indexer_weights=weights,
            cache_kv=cache_kv,
            seq_lens=seq_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            k=k,
            compression_ratio=comp_ratio,
            num_kv_pages_per_block=bkv_p,
            num_queries_per_block=bq_sz,
            enable_early_exit=True,
            cp_size=2,
        )

    # 5. return_scores with enable_early_exit
    with pytest.raises(
        NotImplementedError,
        match="return_scores is not supported with enable_early_exit",
    ):
        streamindex_topk(
            q=q,
            indexer_weights=weights,
            cache_kv=cache_kv,
            seq_lens=seq_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
            k=k,
            compression_ratio=comp_ratio,
            num_kv_pages_per_block=bkv_p,
            num_queries_per_block=bq_sz,
            enable_early_exit=True,
            return_scores=True,
        )


# =====================================================================
# Chunked query-token axis (TPU_STREAMIDX_CHUNK_TOKENS)
# =====================================================================


def align_to(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _verify_padding_at_end(actual_topk_np):
    """Verifies that -1 is only at the end of the innermost dimension."""
    is_minus_one = (actual_topk_np == -1).astype(np.int32)
    violations = np.diff(is_minus_one, axis=-1) < 0
    assert not np.any(violations), (
        "Padding (-1) is not at the end of the innermost dimension"
    )


# `streamindex_topk`'s default `decode_req_batch_size`. `chunk_tokens` must be
# a multiple of it or the kernel raises.
CHUNK_DECODE_REQ_BATCH_SIZE = 4

_HAS = KVLayout.HEAD_ALONG_SUBLANE
# SEQ_ALONG_LANE has its own `copy_in`, which copies each page into its own
# slab of a page-major block instead of a sublane window and reads the schedule
# independently, so it needs its own coverage rather than sharing
# HEAD_ALONG_SUBLANE's.
_SAL = KVLayout.SEQ_ALONG_LANE


class _ChunkInputs(NamedTuple):
    q: np.ndarray
    weights: np.ndarray
    cache_kv: np.ndarray
    # None when the page size is not a multiple of the 128-lane register
    # width, where the SEQ_ALONG_LANE layout does not exist.
    cache_kv_lane: np.ndarray | None
    # [pages, page_size, 1, D], exactly the values the kernel reads back out
    # of the fp8 cache, for the naive reference below.
    dequantized_kv: np.ndarray
    block_table: np.ndarray
    page_indices: np.ndarray


def _fragmented_pages(num_seqs, pages_per_seq=4):
    """Shuffled page assignment, so logical order never matches physical."""
    pages = list(range(num_seqs * pages_per_seq))
    np.random.default_rng(0).shuffle(pages)
    return tuple(
        tuple(pages[i * pages_per_seq : (i + 1) * pages_per_seq])
        for i in range(num_seqs)
    )


@functools.cache
def _chunk_inputs(T_list, block_table_list, page_size, H_I, D) -> _ChunkInputs:
    """Randomized fp8-packed cache and queries for one chunked geometry.

    Only MQA (one KV head) is built: chunking indexes the schedule, which does
    not depend on the KV head count, and every case below uses H_KV = 1.

    Cached because several parameterizations share a geometry and the packing
    runs one JAX quantize per physical page.
    """
    np.random.seed(42)
    num_tokens = sum(T_list)
    q = np.random.randn(num_tokens, H_I, D).astype(np.float32)
    weights = np.random.uniform(-1.5, 1.5, size=(num_tokens, H_I)).astype(np.float32)

    num_pages = max(p for row in block_table_list for p in row) + 1
    float32_kv = np.random.randn(num_pages, page_size, D).astype(np.float32)

    q_lkv_dim = align_to(D, 128)
    width = align_to(q_lkv_dim + q_lkv_dim // 128, 128)
    cache_kv = np.zeros((num_pages, page_size // 4, 4, width), dtype=np.uint8)
    dequantized_kv = np.zeros((num_pages, page_size, 1, D), dtype=np.float32)
    for p in range(num_pages):
        quant, scale = quantize_fp8_ue8m0(jnp.array(float32_kv[p]), D)
        dequantized_kv[p, :, 0] = np.array(quant).astype(np.float32) * np.array(
            scale
        ).astype(np.float32)
        record = np.concatenate(
            [
                np.array(_to_byte_lane(quant)),
                np.array(_to_byte_lane(scale)),
            ],
            axis=-1,
        )
        record = np.pad(record, ((0, 0), (0, width - record.shape[-1])))
        # Token `s` of a page lives at [s // 4, s % 4], the same layout the
        # packing loop in the numerical test above builds element by element.
        cache_kv[p] = record.reshape(page_size // 4, 4, width)

    return _ChunkInputs(
        q=q,
        weights=weights,
        cache_kv=cache_kv,
        cache_kv_lane=(
            np.array(convert_cache_to_seq_along_lane(jnp.array(cache_kv), D))
            if page_size % 128 == 0
            else None
        ),
        dequantized_kv=dequantized_kv,
        block_table=np.array(block_table_list, dtype=np.int32),
        page_indices=np.array(
            [p for row in block_table_list for p in row], dtype=np.int32
        ),
    )


def _chunk_call_kwargs(
    inputs: _ChunkInputs,
    T_list,
    S_list,
    k,
    comp_ratio,
    bq_sz,
    bkv_p,
    kv_layout,
    chunk_tokens,
    return_scores=False,
):
    """Call kwargs for one case; unchunked when `chunk_tokens` is None."""
    # Leading single-token sequences are decodes, the same rule the numerical
    # test above uses to build its distribution.
    num_decodes = 0
    while num_decodes < len(T_list) and T_list[num_decodes] == 1:
        num_decodes += 1

    cache_kv = inputs.cache_kv_lane if kv_layout == _SAL else inputs.cache_kv
    assert cache_kv is not None, "SEQ_ALONG_LANE needs page_size % 128 == 0"
    return dict(
        q=jnp.array(inputs.q),
        indexer_weights=jnp.array(inputs.weights),
        cache_kv=jnp.array(cache_kv),
        seq_lens=jnp.array(np.array(S_list, dtype=np.int32)),
        page_indices=jnp.array(inputs.page_indices),
        cu_q_lens=jnp.array(np.concatenate([[0], np.cumsum(T_list)]).astype(np.int32)),
        distribution=(num_decodes, num_decodes, len(T_list)),
        k=k,
        compression_ratio=comp_ratio,
        num_kv_pages_per_block=bkv_p,
        num_queries_per_block=bq_sz,
        # The early-exit fast path returns `arange` without entering Pallas,
        # which would make every comparison below vacuous.
        enable_early_exit=False,
        return_scores=return_scores,
        kv_layout=kv_layout,
        chunk_tokens=chunk_tokens,
    )


@pytest.mark.parametrize("chunk_tokens", [32, 64])
@pytest.mark.parametrize(
    "T_list",
    [(64, 64), (40, 88)],
    ids=["cuts_on_a_sequence_boundary", "cuts_mid_sequence"],
)
def test_chunked_topk_matches_the_naive_reference(T_list, chunk_tokens):
    """The chunked kernel reproduces the ground truth wherever the cuts land.

    `TestChunkedPipelining` below only compares chunked against unchunked, so
    a fault shared by both paths would survive it. This one holds the chunked
    output against absolute truth instead, over the two cut positions that
    matter: 64/64 lands every cut on a sequence boundary, 40/88 lands every
    cut inside a sequence, so the seam blocks are recomputed and each chunk
    has to rebuild the per-sequence position bookkeeping from its own start.
    """
    page_size, H_I, H_KV, D = 128, 4, 1, 128
    comp_ratio, bq_sz, bkv_p = 1, 8, 2
    S_list = (512, 512)
    # k == the number of candidate positions, so the reference selects every
    # visible column and no tie can make two correct answers differ.
    k = 512

    inputs = _chunk_inputs(T_list, _fragmented_pages(2), page_size, H_I, D)
    kwargs = _chunk_call_kwargs(
        inputs, T_list, S_list, k, comp_ratio, bq_sz, bkv_p, _HAS, chunk_tokens
    )

    hlo = streamindex_topk.lower(**kwargs).as_text()
    assert "_scheduling_group_id" in hlo, (
        f"chunk_tokens={chunk_tokens} did not chunk: no scheduling group id "
        "reached the HLO, so the kernel took the single-pass fallback and "
        "this test would prove nothing"
    )

    actual = np.array(streamindex_topk(**kwargs))
    expected = streamindex_topk_ref(
        q=inputs.q,
        weights=inputs.weights,
        kv=inputs.dequantized_kv,
        block_table=inputs.block_table,
        T_list=list(T_list),
        S_list=list(S_list),
        cu_q_lens=np.concatenate([[0], np.cumsum(T_list)]).astype(np.int32),
        k=k,
        comp_ratio=comp_ratio,
        H_I=H_I,
        H_KV=H_KV,
    )

    _verify_padding_at_end(actual)
    np.testing.assert_array_equal(
        np.sort(actual, axis=-1),
        np.sort(expected, axis=-1),
        err_msg=f"chunked (chunk_tokens={chunk_tokens}) top-k did not match "
        "the naive ground truth",
    )


class TestChunkedPipelining:
    """Chunking the token axis must not change which candidates are selected.

    Chunking splits the score matrix along tokens while the top-k reduces
    along KV positions, so no reduction is ever split and the chunked result
    has to agree with the unchunked one exactly.
    """

    # fmt: off
    @pytest.mark.parametrize(
        "B, T_list, S_list, page_size, H_I, D, k, comp_ratio, bq_sz, bkv_p,"
        " block_table_list, chunk_tokens, kv_layout",
        [
            # 1. Single sequence, highly fragmented block table. Every chunk
            # holds the same tile, so this is the case chunking is most likely
            # to get right; it guards the simple path against regressions.
            pytest.param(
                1, (64,), (512,), 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(1), 16, _HAS,
                id="single_seq_fragmented",
            ),
            # 2. Batched decode (T=1 for every sequence).
            pytest.param(
                8, (1,) * 8, (512,) * 8, 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(8), 4, _HAS,
                id="batched_decode",
            ),
            # 3. High GQA (8 query heads, 1 KV head).
            pytest.param(
                2, (32, 32), (512, 512), 128, 8, 128, 128, 1, 8, 2,
                _fragmented_pages(2), 16, _HAS,
                id="high_gqa",
            ),
            # 4. Multi-batch prefill, sequence boundary inside a chunk.
            pytest.param(
                2, (40, 88), (512, 512), 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(2), 32, _HAS,
                id="boundary_inside_a_chunk",
            ),
            # 5. Multi-batch prefill, sequence boundary exactly on a chunk
            # edge.
            pytest.param(
                2, (64, 64), (512, 512), 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(2), 32, _HAS,
                id="boundary_on_a_chunk_edge",
            ),
            # 6. Dummy sequence / padding: sequence 1 has no query tokens.
            pytest.param(
                3, (32, 0, 32), (512, 0, 512), 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(3), 16, _HAS,
                id="empty_sequence_in_the_middle",
            ),
            # 7. Mixed batch: eight decodes then one prefill. This runs three
            # passes, each chunked off its own schedule. Eight decodes (not
            # four) makes the prefill pass's first chunk hold fewer query
            # blocks than the chunks after it, which is what a missing step
            # offset needs in order to show up at all.
            pytest.param(
                9, (1,) * 8 + (120,), (512,) * 9, 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(9), 32, _HAS,
                id="mixed_decode_and_prefill",
            ),
            # 8. Compression ratio 2, so the candidate count is half the
            # sequence length.
            pytest.param(
                2, (32, 32), (512, 512), 128, 4, 128, 128, 2, 8, 2,
                _fragmented_pages(2), 16, _HAS,
                id="compression_ratio_2",
            ),
            # 9. k above the candidate count, so every candidate is selected
            # and the output is insensitive to score values. Weak on its own,
            # but it is the regime the `enable_early_exit` fast path targets.
            pytest.param(
                2, (32, 32), (512, 512), 128, 4, 128, 1024, 1, 8, 2,
                _fragmented_pages(2), 16, _HAS,
                id="k_above_candidate_count",
            ),
            # 10. SEQ_ALONG_LANE, boundary inside a chunk.
            pytest.param(
                2, (40, 88), (512, 512), 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(2), 32, _SAL,
                id="seq_along_lane_boundary_inside",
            ),
            # 11. SEQ_ALONG_LANE with a larger query block and a wider KV
            # block. `num_bq` is the only schedule term that varies per chunk,
            # because `metadata.py` tiles `num_bkv` across chunks, so the
            # query block size sets how many schedule rows each chunk owns.
            pytest.param(
                2, (64, 64), (512, 512), 128, 4, 128, 128, 1, 16, 4,
                _fragmented_pages(2), 32, _SAL,
                id="seq_along_lane_bq16_bkv4",
            ),
            # 12. SEQ_ALONG_LANE over 256-token pages, so a page holds two
            # 128-lane tiles instead of one.
            pytest.param(
                2, (64, 64), (512, 512), 256, 4, 128, 128, 1, 8, 1,
                _fragmented_pages(2, pages_per_seq=2), 32, _SAL,
                id="seq_along_lane_page256",
            ),
            # 13. A chunk edge that cuts a query block in half.
            pytest.param(
                2, (20, 44), (512, 512), 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(2), 16, _HAS,
                id="partial_query_block",
            ),
            # 14. Ten decodes, so `decode_batch_end` is 10 // 4 * 4 = 8 and
            # the ragged remainder pass (seq_batch_size=1) covers sequences
            # [8, 10).
            pytest.param(
                11, (1,) * 10 + (118,), (512,) * 11, 128, 4, 128, 128, 1, 8, 2,
                _fragmented_pages(11), 32, _HAS,
                id="ragged_decode_remainder",
            ),
        ],
    )
    # fmt: on
    def test_chunking_matches_unchunked(
        self,
        B,
        T_list,
        S_list,
        page_size,
        H_I,
        D,
        k,
        comp_ratio,
        bq_sz,
        bkv_p,
        block_table_list,
        chunk_tokens,
        kv_layout,
    ):
        """Runs one configuration chunked and unchunked, compares selections."""
        assert len(T_list) == B and len(S_list) == B
        assert (page_size * bkv_p) % 256 == 0, (
            f"bkv_sz ({page_size} * {bkv_p}) must be a multiple of 256 for TPU"
            " bfloat16 DMA alignment.")
        assert chunk_tokens % CHUNK_DECODE_REQ_BATCH_SIZE == 0, (
            f"chunk_tokens={chunk_tokens} must be a multiple of"
            f" {CHUNK_DECODE_REQ_BATCH_SIZE}, or a cut can land inside a"
            " batched decode group")
        assert sum(T_list) % chunk_tokens == 0, (
            f"chunk_tokens={chunk_tokens} does not divide {sum(T_list)}"
            " tokens; the kernel would silently fall back to a single"
            " unchunked pass")

        inputs = _chunk_inputs(T_list, block_table_list, page_size, H_I, D)
        common = (inputs, T_list, S_list, k, comp_ratio, bq_sz, bkv_p,
                  kv_layout)
        chunked_kwargs = _chunk_call_kwargs(*common, chunk_tokens)

        # The per-chunk scheduling annotation is the only externally visible
        # proof that more than one chunk was emitted. Without it this would be
        # comparing the unchunked kernel against itself.
        hlo = streamindex_topk.lower(**chunked_kwargs).as_text()
        assert "_scheduling_group_id" in hlo, (
            "no scheduling group annotation: the kernel ran a single unchunked"
            " pass and this comparison would pass trivially")

        chunked = np.array(streamindex_topk(**chunked_kwargs))
        unchunked = np.array(
            streamindex_topk(**_chunk_call_kwargs(*common, None)))

        _verify_padding_at_end(chunked)
        # Top-k returns its indices in unspecified order, so compare them as
        # sets. The scores are distinct by construction, so the set is exact.
        np.testing.assert_array_equal(
            np.sort(chunked, axis=-1),
            np.sort(unchunked, axis=-1),
            err_msg=(f"chunk_tokens={chunk_tokens} changed the selection for"
                     f" T_list={T_list}, bq_sz={bq_sz},"
                     f" kv_layout={kv_layout}; chunking the token axis must be"
                     " exact"),
        )

    def test_chunking_matches_unchunked_with_return_scores(self):
        """`return_scores` adds a second output concatenated per chunk.

        `need_scores` gates a `topk_scores_list` accumulated once per chunk
        and concatenated at the end, and DCP reaches the same code through
        `cp_size > 1`. Every case in the matrix leaves `return_scores` off, so
        without this the per-chunk concatenation is never exercised; the
        existing unchunked scores test only ever runs with one chunk.
        """
        T_list, S_list, chunk_tokens = (40, 88), (512, 512), 32
        inputs = _chunk_inputs(T_list, _fragmented_pages(2), 128, 4, 128)
        common = (inputs, T_list, S_list, 128, 1, 8, 2, _HAS)

        chunked_kwargs = _chunk_call_kwargs(*common,
                                            chunk_tokens,
                                            return_scores=True)
        hlo = streamindex_topk.lower(**chunked_kwargs).as_text()
        assert "_scheduling_group_id" in hlo, (
            "no scheduling group annotation: the kernel ran a single unchunked"
            " pass and this comparison would pass trivially")

        chunked_idx, chunked_scores = streamindex_topk(**chunked_kwargs)
        unchunked_idx, unchunked_scores = streamindex_topk(
            **_chunk_call_kwargs(*common, None, return_scores=True))
        chunked_idx = np.array(chunked_idx)
        chunked_scores = np.array(chunked_scores)
        unchunked_idx = np.array(unchunked_idx)
        unchunked_scores = np.array(unchunked_scores)

        _verify_padding_at_end(chunked_idx)
        # Order is unspecified, so sort each side by its own indices and
        # compare the pairs. Sorting the scores independently would lose the
        # pairing.
        order_c = np.argsort(chunked_idx, axis=-1)
        order_u = np.argsort(unchunked_idx, axis=-1)
        np.testing.assert_array_equal(
            np.take_along_axis(chunked_idx, order_c, axis=-1),
            np.take_along_axis(unchunked_idx, order_u, axis=-1),
            err_msg="chunking changed the selected indices under return_scores",
        )
        np.testing.assert_array_equal(
            np.take_along_axis(chunked_scores, order_c, axis=-1),
            np.take_along_axis(unchunked_scores, order_u, axis=-1),
            err_msg="chunking changed the scores attached to the same indices",
        )

    def test_indivisible_chunk_tokens_runs_a_single_pass(self):
        """A `chunk_tokens` that does not divide the bucket disables chunking.

        The kernel falls back to one pass instead of raising, so a case that
        picks such a size stops covering the chunked path with no visible
        signal. That is exactly how an earlier version of this coverage became
        vacuous, so the rule the cases above depend on is pinned here.
        """
        T_list, S_list, chunk_tokens = (64, 64), (512, 512), 48
        assert sum(T_list) % chunk_tokens != 0, "pick an indivisible size"

        inputs = _chunk_inputs(T_list, _fragmented_pages(2), 128, 4, 128)
        hlo = streamindex_topk.lower(
            **_chunk_call_kwargs(inputs, T_list, S_list, 128, 1, 8, 2, _HAS,
                                 chunk_tokens)).as_text()
        assert "_scheduling_group_id" not in hlo, (
            "an indivisible chunk_tokens emitted more than one chunk; the"
            " fallback that the cases above rely on has changed")


def main(argv):
    del argv

    raise SystemExit(pytest.main([__file__, "-p", "no:cacheprovider"]))


if __name__ == "__main__":
    from absl import app

    app.run(main)


@pytest.mark.parametrize("kv_layout", [_HAS, _SAL], ids=["has", "sal"])
@pytest.mark.parametrize(
    "page_size, bq_sz, bkv_p",
    [
        (128, (1, 128, 128), (32, 32, 16)),
        (128, 8, 2),
        # Two 256-token pages per KV block: SEQ_ALONG_LANE addresses a lane tile
        # by (page, tile within the page), and both are non-zero only here.
        (256, 8, 2),
    ],
    ids=["serving_blocks", "small_blocks", "small_blocks_page256"],
)
@pytest.mark.parametrize("verify_q_len", [6, 7])
def test_static_verify_segment_matches_mixed_pass(
    verify_q_len, page_size, bq_sz, bkv_p, kv_layout
):
    """Verify windows of a fixed length (1 + K) in the distribution's middle
    segment run the static query-length pass (`uniform_q_len`). They must
    select the same positions, with the same scores, as the same step with the
    windows in the mixed segment, and match the naive reference. Covers the 6-
    and 7-row query blocks (padded to 8 rows per head) that only this pass
    runs, in both cache layouts and with the serving block sizes.
    """
    H_I, D, comp_ratio = 4, 128, 1
    T_list = (1, 1, verify_q_len, verify_q_len, verify_q_len, 3, 12)
    B = len(T_list)
    S = 2 * page_size
    S_list = (S,) * B
    # k == the number of candidate positions: every visible column is selected,
    # so no tie at the top-k boundary can make two correct answers differ.
    k = S
    inputs = _chunk_inputs(T_list, _fragmented_pages(B, 2), page_size, H_I, D)
    kwargs = _chunk_call_kwargs(
        inputs,
        T_list,
        S_list,
        k,
        comp_ratio,
        bq_sz,
        bkv_p,
        kv_layout,
        None,
        return_scores=True,
    )
    assert kwargs["distribution"] == (2, 2, B), "windows start on the mixed pass"
    mixed_idx, mixed_scores = (np.array(a) for a in streamindex_topk(**kwargs))
    static_idx, static_scores = (
        np.array(a)
        for a in streamindex_topk(
            **{**kwargs, "distribution": (2, 5, B), "uniform_q_len": verify_q_len}
        )
    )

    expected, expected_scores = streamindex_topk_ref(
        q=inputs.q,
        weights=inputs.weights,
        kv=inputs.dequantized_kv,
        block_table=inputs.block_table,
        T_list=list(T_list),
        S_list=list(S_list),
        cu_q_lens=np.concatenate([[0], np.cumsum(T_list)]).astype(np.int32),
        k=k,
        comp_ratio=comp_ratio,
        H_I=H_I,
        H_KV=1,
        return_scores=True,
    )
    _verify_padding_at_end(static_idx)
    np.testing.assert_array_equal(
        np.sort(static_idx, axis=-1),
        np.sort(expected, axis=-1),
        err_msg="static-q verify pass did not match the naive ground truth",
    )

    # Same positions with bit-identical scores as the mixed pass, row by row,
    # rows outside the segment untouched by the split, and per-position scores
    # matching the naive NumPy reference (so a key-tile lookup bug shared by
    # both passes fails even when k == S selects every visible column).
    def by_position(idx, scores):
        rows = []
        for i, s in zip(idx, scores):
            valid = i >= 0
            order = np.argsort(i[valid], kind="stable")
            rows.append((i[valid][order], s[valid][order]))
        return rows

    assert static_scores.dtype == np.int32
    for row, (mi, ms), (si, ss), (ri, rs) in zip(
        range(len(mixed_idx)),
        by_position(mixed_idx, mixed_scores),
        by_position(static_idx, static_scores),
        by_position(expected, expected_scores),
    ):
        np.testing.assert_array_equal(si, mi, err_msg=f"row {row}: positions differ")
        np.testing.assert_array_equal(ss, ms, err_msg=f"row {row}: scores differ")
        np.testing.assert_array_equal(
            si, ri, err_msg=f"row {row}: ref positions differ"
        )
        # `return_scores` packs f32 scores as i32 bits. Default TPU matmul
        # precision rounds f32 queries to bf16 before f32 accumulation
        # (measured max |diff| ~0.15 here vs scores up to ~90).
        np.testing.assert_allclose(
            ss.view(np.float32),
            rs,
            rtol=1e-2,
            atol=0.3,
            err_msg=f"row {row}: scores differ from naive reference",
        )


@pytest.mark.parametrize("kv_layout", [_HAS, _SAL], ids=["has", "sal"])
@pytest.mark.parametrize(
    "page_size, bkv_p, S_list",
    [
        # Zero-active tile above byte gate (total_pages == 0): exercises the
        # `@pl.when(total_pages > 0)` wait skip with all pages 0xFF-poisoned.
        (256, 32, (0, 0, 0, 0)),
        # Gated block (>= 1 MiB/seq SAL & HAS): zero, sub-page, non-multiple,
        # and multi-page sequences inside one oversized block.
        (256, 32, (0, 17, 257, 1000)),
        # 128-token page gated block (bkv_p=64, >= 1 MiB/seq SAL & HAS).
        (128, 64, (0, 1, 129, 900)),
        # Near-full tile above byte gate (31/32 pages > 37.5%): exercises the
        # static clamped full-block fast path with a 0xFF-poisoned OOB page.
        (1024, 8, (8192, 8192, 8192, 7100)),
        # 4-block gated sequence (buffer_count=3): blocks 0..2 are full
        # (32/32 -> static fast path filling slots 0..2), block 3 is ragged
        # (6/32 <= 37.5% -> tail omitted with a dead peer reusing slot 0).
        (1024, 8, (24576, 24584, 25684, 26884)),
        # Small block below the 1 MiB/seq byte gate (compile-time static path).
        (256, 2, (0, 64, 256, 600)),
    ],
    ids=[
        "all_zero_bkvp32_p256",
        "dsv4_bkvp32_p256_ragged",
        "dsv4_bkvp64_p128_ragged",
        "nearfull_bkvp8_p1024_31_of_32",
        "multiblock_bkvp8_p1024_full_then_ragged",
        "below_gate_bkvp2_p256",
    ],
)
def test_omit_tail_dma_short_odd_ragged_kv(page_size, bkv_p, S_list, kv_layout):
    """0xFF-poisoned OOB tail pages never corrupt outputs; matches bkv_p=1 bit-exact."""
    H_I, D, comp_ratio = 4, 128, 1
    # Use k >= max(S_list) (aligned to 128 for SparseCore top-k's LANES=16
    # requirement) when <= 4096 so the NumPy FP32 reference has no rank-k
    # boundary tie flips; larger blocks use k=2048 and verify exact scores
    # bit-for-bit against the on-device bkv_p=1 static-DMA oracle.
    max_s = max(S_list)
    k = align_to(max(128, max_s), 128) if max_s <= 4096 else 2048
    T_list = (1,) * len(S_list)
    pages_per_seq = max(1, max((s + page_size - 1) // page_size for s in S_list))
    inputs = _chunk_inputs(
        T_list, _fragmented_pages(len(S_list), pages_per_seq), page_size, H_I, D
    )
    kwargs = _chunk_call_kwargs(
        inputs,
        T_list,
        S_list,
        k,
        comp_ratio,
        (1, 8, 8),
        (bkv_p, bkv_p, bkv_p),
        kv_layout,
        None,
        return_scores=True,
    )
    # Point unallocated tail logical pages at a 0xFF-poisoned physical page.
    base_cache = np.asarray(kwargs["cache_kv"])
    poison_page = np.full((1, *base_cache.shape[1:]), 0xFF, dtype=np.uint8)
    poison_id = base_cache.shape[0]
    poison_table = inputs.block_table.copy()
    for row, s in enumerate(S_list):
        poison_table[row, (s + page_size - 1) // page_size :] = poison_id
    poison_kwargs = {
        **kwargs,
        "cache_kv": jnp.array(np.concatenate([base_cache, poison_page], axis=0)),
        "page_indices": jnp.array(poison_table.reshape(-1)),
    }
    actual, actual_scores = (np.array(a) for a in streamindex_topk(**poison_kwargs))
    base, base_scores = (
        np.array(a)
        for a in streamindex_topk(**{**kwargs, "num_kv_pages_per_block": (1, 1, 1)})
    )
    _verify_padding_at_end(actual)
    assert actual_scores.dtype == np.int32
    expected = expected_scores = None
    if k >= max_s:
        expected, expected_scores = streamindex_topk_ref(
            q=inputs.q,
            weights=inputs.weights,
            kv=inputs.dequantized_kv,
            block_table=inputs.block_table,
            T_list=list(T_list),
            S_list=list(S_list),
            cu_q_lens=np.concatenate([[0], np.cumsum(T_list)]).astype(np.int32),
            k=k,
            comp_ratio=comp_ratio,
            H_I=H_I,
            H_KV=1,
            return_scores=True,
        )
        np.testing.assert_array_equal(
            np.sort(actual, axis=-1), np.sort(expected, axis=-1)
        )
    for row in range(len(actual)):
        va, vb = actual[row] >= 0, base[row] >= 0
        oa, ob = (
            np.argsort(actual[row, va], kind="stable"),
            np.argsort(base[row, vb], kind="stable"),
        )
        np.testing.assert_array_equal(actual[row, va][oa], base[row, vb][ob])
        np.testing.assert_array_equal(
            actual_scores[row, va][oa], base_scores[row, vb][ob]
        )
        if expected is not None and expected_scores is not None:
            vr = expected[row] >= 0
            or_ = np.argsort(expected[row, vr], kind="stable")
            np.testing.assert_array_equal(actual[row, va][oa], expected[row, vr][or_])
            np.testing.assert_allclose(
                actual_scores[row, va][oa].view(np.float32),
                expected_scores[row, vr][or_],
                rtol=1e-2,
                atol=0.3,
                err_msg=f"row {row}: scores differ from naive reference",
            )


@pytest.mark.parametrize("kv_layout", [_HAS, _SAL], ids=["has", "sal"])
@pytest.mark.parametrize(
    "H_I, page_size, bkv_p, T_list, S_list, uniform_q_len",
    [
        # Batched decode (bkv_sz=8192, 8 groups): 5/32 (15.6% <= 25%) ->
        # tail loop with zero, sub-page, non-multiple, and multi-group peers.
        (64, 256, 32, (1, 1, 1, 1), (0, 33, 257, 2100), None),
        # Multi-block batched decode (bkv_sz=8192, 2 blocks): block 0 takes
        # straight-line (32/32), block 1 takes tail loop (2/32 <= 25%) with
        # 3 dead peers (exercises bkv_idx > 0 subtraction).
        (64, 1024, 8, (1, 1, 1, 1), (8192, 8192, 8192, 9300), None),
        # Static-Verify (bkv_sz=8192, 8 groups): 1/8 and exact 4/8 (50%)
        # boundary -> tail loop.
        (64, 128, 64, (7, 7), (200, 3500), 7),
        # Multi-block bq=4 (bkv_sz=8192, scores_vmem buffer_count=2): step 0
        # (seq 0 block 0, full 8/8) fills all 64 rows of slot 0, step 1
        # (seq 0 block 1, 2/8) runs tail loop on slot 1 (bkv_idx > 0), and
        # step 2 (seq 1 block 0, 3/8) reuses slot 0 with 40 stale tail rows.
        (32, 1024, 8, (4, 4), (9300, 2500), 4),
        # Below the 8192-key floor (bkv_sz=2048 -> straight-line path).
        (32, 256, 8, (4, 4), (300, 2300), 4),
    ],
    ids=[
        "dsv4_decode_b4_p256_h64",
        "multiblock_decode_b4_p1024_h64",
        "dsv4_verify_q7_p128_h64",
        "multiblock_glm52_bq4_p1024_h32",
        "below_floor_glm52_bq4_p256_h32",
    ],
)
def test_omit_tail_compute_matches_reference(
    H_I, page_size, bkv_p, T_list, S_list, uniform_q_len, kv_layout
):
    """Work-gated tail-compute omission matches ref and bkv_p=1 oracle bit-exact."""
    D, comp_ratio = 128, 1
    # Select every visible position (aligned to 128 for SparseCore top-k's
    # LANES=16 requirement) when <= 4096 so the NumPy FP32 reference has no
    # rank-k boundary tie flips; larger multi-block cases use k=2048 and verify
    # exact scores bit-for-bit against the bkv_p=1 straight-line oracle below.
    max_s = max(S_list)
    k = align_to(max(128, max_s), 128) if max_s <= 4096 else 2048
    pages_per_seq = max(1, max((s + page_size - 1) // page_size for s in S_list))
    inputs = _chunk_inputs(
        T_list, _fragmented_pages(len(S_list), pages_per_seq), page_size, H_I, D
    )
    bq_cfg = (1, uniform_q_len or 8, 128)
    kwargs = _chunk_call_kwargs(
        inputs,
        T_list,
        S_list,
        k,
        comp_ratio,
        bq_cfg,
        (bkv_p, bkv_p, bkv_p),
        kv_layout,
        None,
        return_scores=True,
    )
    if uniform_q_len is not None:
        kwargs["distribution"] = (0, len(T_list), len(T_list))
        kwargs["uniform_q_len"] = uniform_q_len
    actual, actual_scores = (np.array(a) for a in streamindex_topk(**kwargs))
    _verify_padding_at_end(actual)
    assert actual_scores.dtype == np.int32
    expected = expected_scores = None
    if k >= max_s:
        expected, expected_scores = streamindex_topk_ref(
            q=inputs.q,
            weights=inputs.weights,
            kv=inputs.dequantized_kv,
            block_table=inputs.block_table,
            T_list=list(T_list),
            S_list=list(S_list),
            cu_q_lens=np.concatenate([[0], np.cumsum(T_list)]).astype(np.int32),
            k=k,
            comp_ratio=comp_ratio,
            H_I=H_I,
            H_KV=1,
            return_scores=True,
        )
        np.testing.assert_array_equal(
            np.sort(actual, axis=-1), np.sort(expected, axis=-1)
        )

    # bkv_p=1 forces `num_sublanes_bkv <= 8 < 64` (`can_omit_tail=False`) in
    # the same `step_body` reduction order, giving a bit-exact on-device oracle.
    oracle, oracle_scores = (
        np.array(a)
        for a in streamindex_topk(**{**kwargs, "num_kv_pages_per_block": (1, 1, 1)})
    )
    for row in range(len(actual)):
        va, vo = actual[row] >= 0, oracle[row] >= 0
        oa, oo = (
            np.argsort(actual[row, va], kind="stable"),
            np.argsort(oracle[row, vo], kind="stable"),
        )
        np.testing.assert_array_equal(actual[row, va][oa], oracle[row, vo][oo])
        np.testing.assert_array_equal(
            actual_scores[row, va][oa], oracle_scores[row, vo][oo]
        )
        if expected is not None and expected_scores is not None:
            vr = expected[row] >= 0
            or_ = np.argsort(expected[row, vr], kind="stable")
            np.testing.assert_array_equal(actual[row, va][oa], expected[row, vr][or_])
            # `return_scores` packs f32 scores as i32 bits. Default TPU matmul
            # precision rounds f32 queries to bf16 before f32 accumulation;
            # signed error across H_I heads scales with H_I (vs H_I=4 above).
            np.testing.assert_allclose(
                actual_scores[row, va][oa].view(np.float32),
                expected_scores[row, vr][or_],
                rtol=1e-2,
                atol=0.075 * H_I,
                err_msg=f"row {row}: scores differ from naive reference",
            )
