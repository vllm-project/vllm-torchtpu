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
import importlib
import re
from typing import NamedTuple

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
    _effective_row_lengths,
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
):
    """Naive NumPy reference implementation for StreamIndex Top-K."""
    num_tokens = q.shape[0]
    expected_topk = np.full((num_tokens, k), -1, dtype=np.int32)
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
                if s_idx * comp_ratio > q_abs_pos:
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
                if naive_scores[t_idx, idx] == -np.inf:
                    expected_topk[q_start + t_idx, i] = -1
                else:
                    expected_topk[q_start + t_idx, i] = idx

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
# Cases 2 and 6 have q_len-1 rows (the DECODE passes run); the rest have none
# (they are branched around), so both sides of the skip cond are checked.
@pytest.mark.parametrize("skip_empty_decode", [False, True])
def test_streamindex_topk_numerical_correctness(
    skip_empty_decode,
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
        skip_empty_decode=skip_empty_decode,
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

    # Compute expected top-k using exact dequantized keys
    seq_kv = np.concatenate([dequantized_kv[p] for p in range(num_pages)], axis=0)

    naive_scores = np.full((T_seq, max(S_valid, k)), -np.inf, dtype=np.float32)

    for t_idx in range(T_seq):
        for s_idx in range(S_valid):
            score = 0.0
            for h in range(H_I):
                h_kv = h // (H_I // H_KV)
                inner = np.dot(q[t_idx, h], seq_kv[s_idx, h_kv])
                score += max(0.0, inner) * weights[t_idx, h]
            naive_scores[t_idx, s_idx] = score

    expected_topk = np.argsort(-naive_scores, axis=-1)[:, :k]
    for t_idx in range(T_seq):
        for i in range(k):
            idx = expected_topk[t_idx, i]
            if naive_scores[t_idx, idx] == -np.inf:
                expected_topk[t_idx, i] = -1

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
    """One kernel invocation at ``compression_ratio=1``.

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


def _ee_both_paths(q_lens, seq_lens, k, seed=11):
    """Run the same batch with the flag off and on."""
    inputs = _ee_inputs(q_lens, seq_lens, seed)

    def run(enable_early_exit):
        return np.asarray(
            streamindex_topk(
                **{name: jnp.asarray(value) for name, value in inputs.items()},
                k=k,
                compression_ratio=1,
                num_kv_pages_per_block=_EE_BKV_P,
                num_queries_per_block=_EE_BQ_SZ,
                enable_early_exit=enable_early_exit,
            )
        )

    return run(False), run(True)


def _ee_visible_counts(q_lens, seq_lens):
    """Causally visible compressed positions per query token.

    At ``compression_ratio=1`` the queries are the tail of their sequence, so
    query ``i`` of a sequence of length ``S`` sits at absolute position
    ``S - q_len + i`` and sees every position up to and including it.
    """
    counts = []
    for q_len, seq_len in zip(q_lens, seq_lens):
        counts.extend(seq_len - q_len + i + 1 for i in range(q_len))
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


def _ee_assert_every_visible_position(actual, q_lens, seq_lens, k):
    """With the whole batch under k the answer is exact, not a ranking.

    Every visible position wins, so the expected index set is closed-form and
    the check does not depend on score arithmetic at all.
    """
    for token, n_visible in enumerate(_ee_visible_counts(q_lens, seq_lens)):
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


def test_streamindex_topk_verify_requests_counted_as_decode():
    """MTP verify requests counted in distribution[0] select like mixed ones.

    With reorder_batch_threshold > 1 the runner counts (gamma+1)-token verify
    requests as decode. The decode passes are static_q_len=1, so the kernel
    must keep those requests out of them; the result has to match the batch
    declared with only its one-token requests as decode.
    """
    q_lens = (1, 1, 1) + (4,) * 9
    seq_lens = tuple(512 + 384 * i for i in range(len(q_lens)))
    k = 128
    inputs = _ee_inputs(q_lens, seq_lens, seed=5)
    np.testing.assert_array_equal(inputs["distribution"], [3, 3, 12])

    def run(distribution):
        args = {name: jnp.asarray(value) for name, value in inputs.items()}
        args["distribution"] = jnp.asarray(distribution, jnp.int32)
        return np.asarray(
            streamindex_topk(
                **args,
                k=k,
                compression_ratio=1,
                num_kv_pages_per_block=_EE_BKV_P,
                num_queries_per_block=(1, _EE_BQ_SZ, _EE_BQ_SZ),
            )
        )

    as_decode = run([12, 12, 12])
    as_mixed = run([3, 3, 12])
    _ee_assert_full_rows(as_mixed, q_lens, seq_lens, k)
    _ee_assert_same_selection(as_decode, as_mixed)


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
# SEQ_ALONG_LANE has its own `copy_in`, which gathers a page into a lane window
# instead of a sublane window and reads the schedule independently, so it needs
# its own coverage rather than sharing HEAD_ALONG_SUBLANE's.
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
            # 12. SEQ_ALONG_LANE over 256-token pages, so a page spans two
            # lane windows instead of one.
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


# fmt: off
@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "T_list, chunk_tokens, drops_statically",
    [
        # Eight decodes then a prefill: chunk 0 keeps its DECODE passes (the
        # runtime branch is taken), chunks 1-3 start past max_num_seqs=9 and
        # drop theirs statically.
        pytest.param((1,) * 8 + (120,), 32, True, id="decodes_in_chunk0"),
        # Ten decodes: the batched pass covers [0, 8), the ragged remainder
        # pass [8, 10) -- both live in chunk 0 only.
        pytest.param((1,) * 10 + (118,), 32, True, id="ragged_remainder"),
        # Chunks narrower than max_num_seqs: chunk 1 starts at token 4 < 8, so
        # it must keep its DECODE passes (it holds decode rows 4-7), so the
        # census must not shrink.
        pytest.param((1,) * 8, 4, False, id="decode_rows_past_chunk0"),
        # No q_len-1 sequence (the MTP case): chunk 0 takes the MIXED-only
        # branch at runtime, the rest drop the passes statically.
        pytest.param((4,) * 8 + (96,), 32, True, id="no_decode_mtp_like"),
        pytest.param((40, 88), 32, True, id="prefill_only"),
    ],
)
# fmt: on
def test_skip_empty_decode_chunked_is_exact(T_list, chunk_tokens, drops_statically):
    """Dropping DECODE passes from chunks that hold no decode row is exact.

    Bitwise against the same chunked call without the flag (same kernels on
    the rows that matter, so the same order), and as a set against the
    unchunked call. The HLO kernel census is the positive control: the flag
    must actually remove DECODE launches where it should, or the comparison
    is vacuous -- and must keep them in a chunk that holds decode rows.
    """
    B = len(T_list)
    S_list = (512,) * B
    inputs = _chunk_inputs(T_list, _fragmented_pages(B), 128, 4, 128)
    common = (inputs, T_list, S_list, 128, 1, 8, 2, _HAS)
    base_kwargs = _chunk_call_kwargs(*common, chunk_tokens)
    skip_kwargs = dict(base_kwargs, skip_empty_decode_chunked=True)

    base_hlo = streamindex_topk.lower(**base_kwargs).as_text()
    skip_hlo = streamindex_topk.lower(**skip_kwargs).as_text()
    assert "_scheduling_group_id" in skip_hlo, "did not chunk"
    n_base = base_hlo.count("StreamIdxTC-d-")
    n_skip = skip_hlo.count("StreamIdxTC-d-")
    if drops_statically:
        assert n_skip < n_base, (
            f"the flag removed no DECODE launch ({n_skip} vs {n_base})")
    else:
        assert n_skip == n_base, (
            f"the flag dropped DECODE passes from a chunk holding decode rows"
            f" ({n_skip} vs {n_base})")

    base = np.array(streamindex_topk(**base_kwargs))
    skip = np.array(streamindex_topk(**skip_kwargs))
    unchunked = np.array(streamindex_topk(**_chunk_call_kwargs(*common, None)))
    np.testing.assert_array_equal(
        skip, base,
        err_msg="skip_empty_decode_chunked changed the chunked output")
    np.testing.assert_array_equal(
        np.sort(skip, axis=-1), np.sort(unchunked, axis=-1),
        err_msg="skip_empty_decode_chunked disagrees with the unchunked call")


# fmt: off
@pytest.mark.parametrize(
    "T_list,S_list,cp_size,cp_rank,bkv_p",
    [
        # MTP decode buckets: every request q_len 4 (the MIXED pass at bq 4).
        pytest.param((4,), (9001,), 1, 0, 8, id="b1"),
        pytest.param(
            (4, 4, 4), (9001, 2052, 260), 1, 0, 8, id="b3_block_and_page_edges"
        ),
        pytest.param(
            (4, 4), (8 * 9000 + 3, 8 * 2047 + 1), 8, 3, 32, id="dcp8_rank3_bkvp32"
        ),
        # Prefill-like rows in a small bucket: q_len not a multiple of 4,
        # causal limits that vary inside a block.
        pytest.param((4, 21), (5003, 3021), 1, 0, 16, id="partial_q_blocks"),
        # A rank owning nothing of a short sequence.
        pytest.param((4, 4), (9, 8 * 4000), 8, 5, 16, id="dcp8_rank5_empty_seq"),
    ],
)
# fmt: on
def test_decode_pack_is_bitwise(T_list, S_list, cp_size, cp_rank, bkv_p):
    """TPU_STREAMIDX_DECODE_PACK (packed body + page-major KV) is exact.

    Indices and scores bitwise against the same call with the flag off. The
    kernel name in the HLO is the positive control: the packed, page-major
    kernel must be the one that ran, or the comparison is vacuous.
    """
    B = len(T_list)
    page_size, H_I, D = 256, 32, 128
    pages_per_seq = 40
    inputs = _chunk_inputs(
        T_list, _fragmented_pages(B, pages_per_seq), page_size, H_I, D
    )
    kwargs = _chunk_call_kwargs(
        inputs, T_list, S_list, 2048, 1, 4, bkv_p, _SAL, None, return_scores=True
    )
    kwargs["q"] = kwargs["q"].astype(jnp.float8_e4m3fn)
    kwargs["distribution"] = jnp.array([0, 0, B], jnp.int32)
    kwargs["skip_empty_decode"] = True
    if cp_size > 1:
        kwargs.update(cp_size=cp_size, cp_rank=cp_rank, interleave_size=4)
    off_hlo = streamindex_topk.lower(**kwargs).as_text()
    on_hlo = streamindex_topk.lower(**kwargs, decode_pack=True).as_text()
    assert "-pk-pm" in on_hlo and "-pk-pm" not in off_hlo, "packed kernel not built"

    off_idx, off_scores = streamindex_topk(**kwargs)
    on_idx, on_scores = streamindex_topk(**kwargs, decode_pack=True)
    np.testing.assert_array_equal(
        np.array(on_idx), np.array(off_idx), err_msg="decode_pack changed indices")
    np.testing.assert_array_equal(
        np.array(on_scores).view(np.int32), np.array(off_scores).view(np.int32),
        err_msg="decode_pack changed scores")


# fmt: off
@pytest.mark.parametrize("decode_ring", [2, 6, 8])
@pytest.mark.parametrize(
    "T_list,S_list,cp_size,cp_rank,bkv_p,chunk",
    [
        # Every visible key is in the top-k (k = 2048), so every score of the
        # pass is compared; one-page blocks give more steps than ring slots.
        pytest.param((4, 4, 4), (2000, 1537, 260), 1, 0, 1, None, id="all_keys_b3"),
        pytest.param(
            (4, 4, 4, 4, 4), (8 * 1900 + 3, 8 * 1500 + 1, 8 * 300, 9, 8 * 2047),
            8, 3, 1, None, id="all_keys_dcp8_rank3",
        ),
        # Long contexts at the served block sizes.
        pytest.param((4, 4, 4), (9001, 2052, 260), 1, 0, 16, None, id="b3_bkvp16"),
        pytest.param(
            (4, 4), (8 * 9000 + 3, 8 * 2047 + 1), 8, 3, 32, None, id="dcp8_rank3_bkvp32"
        ),
        # q_len not a multiple of 4, and requests cut by chunks.
        pytest.param((4, 21), (5003, 3021), 1, 0, 16, None, id="partial_q_blocks"),
        pytest.param(
            (4, 4, 20, 36), (9001, 2052, 5003, 3021), 1, 0, 8, 16, id="chunked"
        ),
    ],
)
# fmt: on
def test_decode_ring_is_bitwise(T_list, S_list, cp_size, cp_rank, bkv_p, chunk,
                                decode_ring):
    """TPU_STREAMIDX_DECODE_RING (manual KV ring, resident q and weights) is exact.

    Indices and scores bitwise against the packed page-major emit_pipeline
    pass on the same inputs. The kernel name in the HLO is the positive
    control: the ring kernel must be the one that ran, or the comparison is
    vacuous.
    """
    B = len(T_list)
    page_size, H_I, D = 256, 32, 128
    pages_per_seq = 40
    inputs = _chunk_inputs(
        T_list, _fragmented_pages(B, pages_per_seq), page_size, H_I, D
    )
    kwargs = _chunk_call_kwargs(
        inputs, T_list, S_list, 2048, 1, 4, bkv_p, _SAL, chunk, return_scores=True
    )
    kwargs["q"] = kwargs["q"].astype(jnp.float8_e4m3fn)
    kwargs["distribution"] = jnp.array([0, 0, B], jnp.int32)
    kwargs.update(skip_empty_decode=True, decode_pack=True)
    if cp_size > 1:
        kwargs.update(cp_size=cp_size, cp_rank=cp_rank, interleave_size=4)
    tag = f"-pk-pm-rg{decode_ring}"
    off_hlo = streamindex_topk.lower(**kwargs).as_text()
    on_hlo = streamindex_topk.lower(**kwargs, decode_ring=decode_ring).as_text()
    assert tag in on_hlo and "-rg" not in off_hlo, "ring kernel not built"

    off_idx, off_scores = streamindex_topk(**kwargs)
    on_idx, on_scores = streamindex_topk(**kwargs, decode_ring=decode_ring)
    n_tok = sum(T_list)
    assert (np.array(off_idx)[:n_tok] >= 0).any(), "vacuous: no index selected"
    np.testing.assert_array_equal(
        np.array(on_idx), np.array(off_idx), err_msg="decode_ring changed indices")
    np.testing.assert_array_equal(
        np.array(on_scores).view(np.int32), np.array(off_scores).view(np.int32),
        err_msg="decode_ring changed scores")


# fmt: off
@pytest.mark.parametrize(
    "T_list,S_list,cp_size,cp_rank",
    [
        # Last blocks at 1, 2431 (half), 4102 (whole) and 829 local keys of a
        # 32-page block, plus a request shorter than one block.
        pytest.param(
            (4, 4, 4, 4, 4), (8 * 8193, 8 * 27007, 8 * 20486, 8 * 25404, 8 * 3000),
            8, 3, id="dcp8_rank3",
        ),
        pytest.param((4, 4, 4), (9001, 12289, 260), 1, 0, id="b3"),
    ],
)
# fmt: on
def test_decode_tail_prefix_is_bitwise(
    monkeypatch, request, T_list, S_list, cp_size, cp_rank
):
    """A request's last block whose keys fit its first half: the packed ring
    scores (and copies in) only that half, at half the score pitch. Indices and
    scores are bit-identical to scoring every block whole. Positive control:
    the half step must be in the kernel the comparison runs."""
    mod = importlib.import_module(
        "vllm_torchtpu.kernels.deepseek_v4.streamindex_topk.streamindex_topk"
    )
    B = len(T_list)
    page_size, H_I, D = 256, 32, 128
    pages_per_seq = 128
    inputs = _chunk_inputs(
        T_list, _fragmented_pages(B, pages_per_seq), page_size, H_I, D
    )
    kwargs = _chunk_call_kwargs(
        inputs, T_list, S_list, 2048, 1, 4, 32, _SAL, None, return_scores=True
    )
    kwargs["q"] = kwargs["q"].astype(jnp.float8_e4m3fn)
    kwargs["distribution"] = jnp.array([0, 0, B], jnp.int32)
    kwargs.update(skip_empty_decode=True, decode_pack=True, decode_ring=6)
    if cp_size > 1:
        kwargs.update(cp_size=cp_size, cp_rank=cp_rank, interleave_size=4)
    assert mod._DECODE_PACK_OPTS["tail_min_keys"] == 4096
    on_hlo = streamindex_topk.lower(**kwargs).as_text()
    on_idx, on_scores = streamindex_topk(**kwargs)
    monkeypatch.setitem(mod._DECODE_PACK_OPTS, "tail_min_keys", 0)
    jax.clear_caches()
    # The jit cache does not key on _DECODE_PACK_OPTS: drop the prefix-off kernel.
    request.addfinalizer(jax.clear_caches)
    off_hlo = streamindex_topk.lower(**kwargs).as_text()
    off_idx, off_scores = streamindex_topk(**kwargs)
    assert on_hlo != off_hlo, "half step not built"
    n_tok = sum(T_list)
    assert (np.array(off_idx)[:n_tok] >= 0).any(), "vacuous: no index selected"
    np.testing.assert_array_equal(
        np.array(on_idx)[:n_tok], np.array(off_idx)[:n_tok],
        err_msg="half step changed indices")
    np.testing.assert_array_equal(
        np.array(on_scores)[:n_tok].view(np.int32),
        np.array(off_scores)[:n_tok].view(np.int32),
        err_msg="half step changed scores")


# fmt: off
@pytest.mark.parametrize(
    "T_list,S_list,cp_size,cp_rank,bkv_p,chunk",
    [
        # MTP decode: no q_len-1 row, the skip-empty cond takes the MIXED-only
        # branch and the lazy DECODE schedules are never built.
        pytest.param((4,), (9001,), 1, 0, 32, None, id="b1_mtp"),
        pytest.param((4, 4, 4), (8 * 9000 + 3, 8 * 2047 + 1, 260), 8, 3, 16, None,
                     id="b3_dcp8_rank3"),
        # q_len-1 rows: the DECODE passes run, on schedules built in the branch
        # (batched pass empty at 2 decodes, remainder pass not).
        pytest.param((1, 1, 4, 4), (5000, 777, 9001, 260), 1, 0, 16, None,
                     id="decode_rows_lazy"),
        pytest.param((1, 1, 1, 1, 1, 4, 21), (5000, 777, 3000, 9, 8 * 4000, 9001, 3021),
                     8, 5, 16, None, id="decode_batched_dcp8_rank5"),
        # Chunked: the MIXED schedule branchless; every decode row is in chunk
        # 0, so the DECODE schedules are built in its branch.
        pytest.param((1, 1, 4, 250), (5000, 777, 9001, 3021), 1, 0, 16, 64,
                     id="chunked"),
    ],
)
# fmt: on
def test_shared_meta_is_bitwise(T_list, S_list, cp_size, cp_rank, bkv_p, chunk):
    """TPU_STREAMIDX_SHARED_META builds the same kernel operands, so the same result.

    Indices and scores bitwise against the same call with the flag off. The
    positive control is structural: the flag must remove exactly the MIXED
    schedule's empty-pass cond from the lowered program, or nothing changed.
    Whether XLA then keeps one copy per step is a whole-program decision (a
    two-call toy keeps two; the served 78-layer program keeps one), so it is
    checked on the served program's profile, not here.
    """
    B = len(T_list)
    page_size, H_I, D = 256, 32, 128
    pages_per_seq = 40
    inputs = _chunk_inputs(
        T_list, _fragmented_pages(B, pages_per_seq), page_size, H_I, D
    )
    kwargs = _chunk_call_kwargs(
        inputs, T_list, S_list, 2048, 1, 4, bkv_p, _SAL, chunk, return_scores=True
    )
    kwargs["q"] = kwargs["q"].astype(jnp.float8_e4m3fn)
    kwargs["distribution"] = jnp.array(kwargs["distribution"], jnp.int32)
    kwargs.update(skip_empty_decode=True, skip_empty_decode_chunked=True,
                  decode_pack=True)
    if cp_size > 1:
        kwargs.update(cp_size=cp_size, cp_rank=cp_rank, interleave_size=4)
    off_hlo = streamindex_topk.lower(**kwargs).as_text()
    on_hlo = streamindex_topk.lower(**kwargs, shared_meta=True).as_text()
    n_off, n_on = off_hlo.count("stablehlo.case"), on_hlo.count("stablehlo.case")
    assert n_on == n_off - 1, f"MIXED cond not dropped ({n_off} -> {n_on})"

    off_idx, off_scores = streamindex_topk(**kwargs)
    on_idx, on_scores = streamindex_topk(**kwargs, shared_meta=True)
    n_tok = sum(T_list)
    assert (np.array(off_idx)[:n_tok] >= 0).any(), "vacuous: no index selected"
    np.testing.assert_array_equal(
        np.array(on_idx), np.array(off_idx), err_msg="shared_meta changed indices")
    np.testing.assert_array_equal(
        np.array(on_scores).view(np.int32), np.array(off_scores).view(np.int32),
        err_msg="shared_meta changed scores")


def _count_outside_cond(jaxpr, primitive: str) -> int:
    """Equations of `primitive` in `jaxpr` and its sub-jaxprs, not counting
    any under a `cond`."""
    n = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "cond":
            continue
        n += eqn.primitive.name == primitive
        for param in eqn.params.values():
            sub = getattr(param, "jaxpr", param)
            if hasattr(sub, "eqns"):
                n += _count_outside_cond(sub, primitive)
    return n


# fmt: off
@pytest.mark.parametrize(
    "T_list,S_list,chunk",
    [
        # Served PP prefill shape: chunked, q_len-1 rows in chunk 0 only.
        pytest.param((1, 1, 4, 250), (5000, 777, 9001, 3021), 64, id="chunked"),
        pytest.param((1, 1, 4, 250), (5000, 777, 9001, 3021), None, id="unchunked"),
    ],
)
# fmt: on
def test_early_exit_builds_the_schedule_outside_its_cond(T_list, S_list, chunk):
    """Under `enable_early_exit` the step schedule is built before the
    early-exit cond, where XLA can keep one copy for every indexer layer (a
    cond's branches are never CSE'd), and the result is unchanged.

    The structural check: the MIXED schedule's scatter-add sits outside every
    cond in the traced program. Bitwise: early exit on and off agree on a
    batch the scoring path serves.
    """
    B = len(T_list)
    inputs = _chunk_inputs(T_list, _fragmented_pages(B, 40), 256, 32, 128)
    kwargs = _chunk_call_kwargs(inputs, T_list, S_list, 2048, 1, 4, 16, _SAL, chunk)
    kwargs["q"] = kwargs["q"].astype(jnp.float8_e4m3fn)
    kwargs["distribution"] = jnp.array(kwargs["distribution"], jnp.int32)
    kwargs.update(skip_empty_decode=True, skip_empty_decode_chunked=True,
                  decode_pack=True, shared_meta=True)
    on = dict(kwargs, enable_early_exit=True)
    jaxpr = jax.make_jaxpr(functools.partial(streamindex_topk, **on))().jaxpr
    assert _count_outside_cond(jaxpr, "scatter-add") >= 1, (
        "the schedule is built inside the early-exit cond")

    off_idx = np.array(streamindex_topk(**kwargs))
    on_idx = np.array(streamindex_topk(**on))
    assert (off_idx[: sum(T_list)] >= 0).any(), "vacuous: no index selected"
    np.testing.assert_array_equal(
        on_idx, off_idx, err_msg="early exit changed the scoring path's indices")


# fmt: off
@pytest.mark.parametrize(
    "flags",
    [
        pytest.param(dict(chunk_tables=True), id="chunk_tables"),
        pytest.param(dict(causal_blocks=True), id="causal_blocks"),
        pytest.param(dict(chunk_tables=True, causal_blocks=True), id="both"),
    ],
)
@pytest.mark.parametrize(
    "T_list,S_list,cp_size,cp_rank,bkv_p,chunk,kv_layout",
    [
        # Prefill at the served block sizes: requests cut by chunks, 16-page
        # KV blocks past a sequence's last page.
        pytest.param((300, 600, 124), (9001, 7000, 3021), 1, 0, 16, 256, _SAL,
                     id="prefill"),
        # Block boundaries (4096 keys) inside requests: early chunks see fewer
        # blocks than the sequence holds.
        pytest.param((300, 600, 124), (8300, 4500, 3021), 1, 0, 16, 64, _SAL,
                     id="causal_cuts"),
        # Four sequences in every chunk, short and long.
        pytest.param((16,) * 16, tuple(260 + 613 * i for i in range(16)), 1, 0, 16,
                     64, _SAL, id="many_seqs_per_chunk"),
        # q_len-1 rows: the DECODE remainder pass is chunked too.
        pytest.param((1, 1, 4, 250), (5000, 777, 9001, 3021), 1, 0, 16, 64, _SAL,
                     id="decode_rows"),
        pytest.param((4, 4, 120), (8 * 1200 + 3, 9, 8 * 1100), 8, 3, 2, 32, _SAL,
                     id="dcp8_rank3"),
        pytest.param((300, 600, 124), (8300, 4500, 3021), 1, 0, 16, 64,
                     _HAS, id="causal_cuts_head_along_sublane"),
    ],
)
# fmt: on
def test_chunk_tables_and_causal_blocks_are_bitwise(
    T_list, S_list, cp_size, cp_rank, bkv_p, chunk, flags, kv_layout
):
    """TPU_STREAMIDX_CHUNK_TABLES (per-chunk page table and schedule rows
    copied into SMEM in the kernel) and TPU_STREAMIDX_CAUSAL_BLOCKS (segments
    score only the KV blocks their last row sees) are exact.

    Indices and scores bitwise against the same call with the flags off. The
    lowered programs must differ, or the comparison is vacuous.
    """
    B = len(T_list)
    page_size, H_I, D = 256, 32, 128
    # Chunk tables copy 128-word pieces: the page table must be a multiple.
    pages_per_seq = 128
    inputs = _chunk_inputs(
        T_list, _fragmented_pages(B, pages_per_seq), page_size, H_I, D
    )
    kwargs = _chunk_call_kwargs(
        inputs, T_list, S_list, 2048, 1, (1, 128, 256), (8, 2, bkv_p), kv_layout,
        chunk, return_scores=True,
    )
    kwargs["q"] = kwargs["q"].astype(jnp.float8_e4m3fn)
    kwargs["distribution"] = jnp.array(kwargs["distribution"], jnp.int32)
    kwargs.update(skip_empty_decode=True, skip_empty_decode_chunked=True,
                  decode_pack=True, shared_meta=True)
    if cp_size > 1:
        kwargs.update(cp_size=cp_size, cp_rank=cp_rank, interleave_size=4)
    off_hlo = streamindex_topk.lower(**kwargs).as_text()
    on_hlo = streamindex_topk.lower(**kwargs, **flags).as_text()
    assert on_hlo != off_hlo, f"{flags} built the same program"

    off_idx, off_scores = streamindex_topk(**kwargs)
    on_idx, on_scores = streamindex_topk(**kwargs, **flags)
    n_tok = sum(T_list)
    assert (np.array(off_idx)[:n_tok] >= 0).any(), "vacuous: no index selected"
    np.testing.assert_array_equal(
        np.array(on_idx), np.array(off_idx), err_msg=f"{flags} changed indices")
    np.testing.assert_array_equal(
        np.array(on_scores).view(np.int32), np.array(off_scores).view(np.int32),
        err_msg=f"{flags} changed scores")


# =====================================================================
# overlap_fn (TPU_INDEXER_QB_OVERLAP without DCP): the MLA q_b projection
# under the last chunk's SparseCore top-k, exact.
# =====================================================================


# fmt: off
_OVERLAP_CASES = [
    # Chunked prefill: q_b takes `xla_quantized_matmul`, pinned to the last chunk.
    pytest.param((1, 1, 4, 250), (5000, 777, 9001, 3021), 64, id="prefill_chunked"),
    # Decode rows: q_b takes the fp8_skinny kernel, one chunk.
    pytest.param((1, 1, 1, 1, 4, 4, 4), (5000, 777, 3000, 90, 9001, 260, 3021), None,
                 id="decode16"),
    # Every sequence under k: the early-exit branch runs q_b unpinned.
    pytest.param((4, 4), (100, 1000), None, id="early_exit"),
]
# fmt: on


def _overlap_case(T_list, S_list, chunk):
    """Served-style kwargs (early exit on) and the q_b operands at GLM-5.2's
    shape for one batch."""
    from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny

    B = len(T_list)
    inputs = _chunk_inputs(T_list, _fragmented_pages(B, 40), 256, 32, 128)
    kwargs = _chunk_call_kwargs(inputs, T_list, S_list, 2048, 1, 4, 16, _SAL, chunk)
    kwargs["q"] = kwargs["q"].astype(jnp.float8_e4m3fn)
    kwargs["distribution"] = jnp.array(kwargs["distribution"], jnp.int32)
    kwargs.update(
        skip_empty_decode=True,
        skip_empty_decode_chunked=True,
        decode_pack=True,
        shared_meta=True,
        enable_early_exit=True,
    )
    m = sum(T_list)
    kx, kw, ks = jax.random.split(jax.random.key(m), 3)
    x = (jax.random.normal(kx, (m, 2048), jnp.float32) * 0.5).astype(jnp.bfloat16)
    w = (jax.random.normal(kw, (2048, 16384), jnp.float32) * 0.05).astype(
        jnp.float8_e4m3fn
    )
    s = jax.random.uniform(ks, (16384,), jnp.float32, 0.5, 1.5)
    assert fp8_skinny.supports(m, w, s) == (m <= 16)
    return kwargs, (x, w, s)


@pytest.mark.parametrize("T_list,S_list,chunk", _OVERLAP_CASES)
def test_overlap_fn_is_exact(T_list, S_list, chunk):
    """q from the op is bit for bit what the q_b layer computes on its own
    (`_fp8_linear_pallas_jax`, q_b_proj's function), the top-k is unchanged,
    and the positive control (one weight byte changed) is caught."""
    from vllm_torchtpu.layers.adapter.linear_common import _fp8_linear_pallas_jax

    kwargs, (x, w, s) = _overlap_case(T_list, S_list, chunk)
    want_topk = np.asarray(streamindex_topk(**kwargs))
    want_q = np.asarray(jax.jit(_fp8_linear_pallas_jax)(x, w, s))

    ov = dict(overlap_fn=_fp8_linear_pallas_jax, overlap_args=(x, w, s))
    got_topk, got_q = streamindex_topk(**kwargs, **ov)
    np.testing.assert_array_equal(np.asarray(got_topk), want_topk)
    np.testing.assert_array_equal(
        np.asarray(got_q).view(np.uint16), want_q.view(np.uint16)
    )

    w_bad = w.at[0, 0].set(jnp.float8_e4m3fn(3.0))
    _, bad_q = streamindex_topk(**kwargs, **{**ov, "overlap_args": (x, w_bad, s)})
    assert (np.asarray(bad_q).view(np.uint16) != want_q.view(np.uint16)).any(), (
        "a changed q_b weight byte left q bit-identical: the comparison is blind"
    )


def test_overlap_fn_is_scheduled_under_the_last_sparsecore_call():
    """Chunked prefill: the q_b matmul lands between the last chunk's
    SparseCore top-k start and its done, where the TensorCore otherwise idles."""
    from vllm_torchtpu.layers.adapter.linear_common import _fp8_linear_pallas_jax

    T_list, S_list, chunk = _OVERLAP_CASES[0].values
    kwargs, qb = _overlap_case(T_list, S_list, chunk)
    text = (
        streamindex_topk.lower(
            **kwargs, overlap_fn=_fp8_linear_pallas_jax, overlap_args=qb
        )
        .compile()
        .as_text()
    )
    q_shape = f"bf16[{sum(T_list)},16384]"
    # The scheduled computation that holds the chunks' SparseCore calls.
    for comp in text.split("\n\n"):
        names = [
            re.match(r"\s*(?:ROOT )?%?([\w.-]+) = (\S+)", ln)
            for ln in comp.splitlines()
        ]
        sc = [
            (i, m.group(1))
            for i, m in enumerate(names)
            if m and m.group(1).startswith("sc_topk") and "call-" in m.group(1)
        ]
        if len(sc) >= 2:
            break
    else:
        raise AssertionError("no computation with the chunks' SparseCore calls")
    starts = [i for i, n in sc if "call-start" in n]
    dones = [i for i, n in sc if "call-done" in n]
    qb_ops = [
        i
        for i, m in enumerate(names)
        if m and m.group(2).startswith(q_shape) and "fusion" in m.group(1)
    ]
    assert qb_ops, f"no {q_shape} fusion in the SparseCore computation"
    assert starts[-1] < qb_ops[0] and qb_ops[-1] < dones[-1], (sc, qb_ops)


def _row_lengths_by_definition(
    seq_lens, cu_q_lens, num_seqs, num_tokens, num_positions, cr, cp_rank, cp_size, ic
):
    """Per token: its sequence's visible compressed positions this rank owns."""
    out = np.zeros(num_tokens, np.int64)
    for s in range(num_seqs):
        for t in range(cu_q_lens[s], cu_q_lens[s + 1]):
            pos = seq_lens[s] - (cu_q_lens[s + 1] - cu_q_lens[s]) + t - cu_q_lens[s]
            visible = min(seq_lens[s] // cr, pos // cr + 1)
            if cp_size > 1:
                full, rem = divmod(visible, cp_size * ic)
                visible = full * ic + min(max(rem - cp_rank * ic, 0), ic)
            out[t] = min(visible, num_positions)
    return out


@pytest.mark.parametrize("seed", range(6))
def test_effective_row_lengths_match_their_definition(seed):
    """Row lengths of real, padding and empty-sequence tokens, with the unused
    sequence slots holding junk, for plain and context-parallel ranks."""
    rng = np.random.default_rng(seed)
    max_num_seqs, num_tokens = 16, 512
    num_seqs = int(rng.integers(1, max_num_seqs + 1))
    q_lens = rng.integers(0, 2 * num_tokens // num_seqs, num_seqs)
    q_lens[rng.integers(num_seqs)] = 0
    q_lens = np.minimum(np.cumsum(q_lens), num_tokens - 3)
    cu_q_lens = np.zeros(max_num_seqs + 1, np.int32)
    cu_q_lens[1 : num_seqs + 1] = q_lens
    cu_q_lens[num_seqs + 1 :] = rng.integers(0, 4 * num_tokens, max_num_seqs - num_seqs)
    seq_lens = rng.integers(0, 300_000, max_num_seqs).astype(np.int32)
    seq_lens[:num_seqs] += np.diff(cu_q_lens[: num_seqs + 1])
    for cr, num_positions, cp_size, cp_rank, ic in (
        (1, 1 << 20, 1, 0, 1),
        (4, 2048, 1, 0, 1),
        (4, 1 << 20, 8, int(rng.integers(8)), 4),
    ):
        got = _effective_row_lengths(
            jnp.asarray(seq_lens),
            jnp.asarray(cu_q_lens),
            jnp.asarray([0, 0, num_seqs], jnp.int32),
            num_tokens,
            num_positions,
            cr,
            cp_rank=cp_rank,
            cp_size=cp_size,
            interleave_c=ic,
        )
        want = _row_lengths_by_definition(
            seq_lens,
            cu_q_lens,
            num_seqs,
            num_tokens,
            num_positions,
            cr,
            cp_rank,
            cp_size,
            ic,
        )
        np.testing.assert_array_equal(
            np.asarray(got), want, err_msg=f"{cr=} {cp_size=}"
        )


def main(argv):
    del argv

    raise SystemExit(pytest.main([__file__, "-p", "no:cacheprovider"]))


if __name__ == "__main__":
    from absl import app

    app.run(main)
