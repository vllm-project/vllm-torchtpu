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
"""Pooled (unified-KV-pool) KDA path against the dense two-cache path.

With value heads up to 128 wide, the pooled op gathers each request's conv/SSM
regions out of its pool block into dense batch-local buffers, runs the fused
conv1d + GDN v3 kernel, and scatters the updated states back. Wider value
heads (OLMo 3.5) run the same kernel in place on the pool. The pool stores the
recurrent state row-major. The dense reference is the same fused core with
identity indices over null-slot-prepended buffers: identical values into the
same kernel, so the paths agree up to any reassociation XLA applies around the
state buffers (the conv state update is pure data movement and stays bitwise
exact).
"""

import dataclasses
import math
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from vllm.v1.kv_cache_layout import KVCacheLayout as VllmKVCacheLayout

from tests.kernels.gdn.v3.gdn_pool_state_utils import (
    WORDS_PER_GRANULE,
    read_states,
    write_states,
)
from vllm_torchtpu.gdn_pool_layout import derive_pooled_gdn_state_layout
from vllm_torchtpu.kernels import pool_adapters
from vllm_torchtpu.layers.adapter.custom_ops import kda_attention_op
from vllm_torchtpu.layers.adapter.custom_ops.kda_attention_op import (
    _build_fused_core,
    _pooled_kda_core,
)


def _pool_pack(pool_dtype):
    """Tokens one packed row holds: the packing axis fills a 32-bit word."""
    return 4 // jnp.dtype(pool_dtype).itemsize


@dataclasses.dataclass(frozen=True)
class _Geometry:
    """One TP shard's KDA geometry and the pool it lives in."""

    num_heads: int
    head_k: int
    head_v: int
    kernel_size: int
    num_blocks: int
    # Pool rows per block, and the pool dims of one row: `row_heads`, then
    # the packing axis, then `lanes`.
    block_size: int
    lanes: int
    row_heads: tuple[int, ...] = ()
    beta_scale: float = 1.0
    # Kernel-block rows for the manager-block split test.
    split_rows: int = 1

    @property
    def conv_dim(self):
        return self.num_heads * (2 * self.head_k + self.head_v)

    @property
    def tok_bytes(self):
        # Independent of the pool dtype: the packing axis fills a word.
        return math.prod(self.row_heads) * 4 * self.lanes

    @property
    def layout(self):
        ssm_elems = self.num_heads * self.head_k * self.head_v
        conv_elems = (self.kernel_size - 1) * self.conv_dim
        return derive_pooled_gdn_state_layout(
            ssm_bytes=ssm_elems * 4,
            conv_bytes=conv_elems * 4,
            token_bytes=self.tok_bytes,
        )

    @property
    def ssm_region_rows(self):
        return self.layout.ssm_tokens * self.tok_bytes // (4 * self.head_v)

    @property
    def conv_region_rows(self):
        return self.layout.conv_tokens * self.tok_bytes // (4 * self.lanes)

    def pool_row(self, pool_dtype=jnp.bfloat16):
        return (*self.row_heads, _pool_pack(pool_dtype), self.lanes)

    def pool_block_tokens(self, pool_dtype=jnp.bfloat16):
        # A 4-D MLA pool packs its third dim's worth of tokens per row; a
        # 5-D RPA pool (row_heads set) holds one token per row.
        if self.row_heads:
            return self.block_size
        return self.block_size * _pool_pack(pool_dtype)


# Kimi-Linear TP8 shard geometry on an MLA pool. The block size is the
# smallest row count that holds the fp32 SSM (103 rows) plus the fp32 conv
# region (8 rows); an fp8 pool packs 4 tokens in the same row.
KIMI = _Geometry(
    num_heads=4,
    head_k=128,
    head_v=128,
    kernel_size=4,
    num_blocks=5,
    block_size=111,
    lanes=640,
)
# OLMo 3.5 TP8 shard geometry: one KDA head with a value head twice as wide
# as the key head and beta scaled by 2, on a 256-lane RPA pool with one KV
# head (1024 B per token). The state takes 512 + 16 tokens; the block keeps
# 16 more attention rows, and splits into 16-row kernel blocks.
OLMO = _Geometry(
    num_heads=1,
    head_k=256,
    head_v=512,
    kernel_size=4,
    num_blocks=5,
    block_size=544,
    lanes=256,
    row_heads=(1,),
    beta_scale=2.0,
    split_rows=16,
)
# OLMo's KDA head shape with two KDA heads, on an RPA pool with two KV-head
# groups per rank (`row_heads=(2,)`, 2048 B per token), as a model with more
# KV heads per rank would have. Not an OLMo 3.5 TP split (its four KV heads
# leave one per rank at TP4); it covers an RPA pool whose third dim is not 1,
# which the op must not read as tokens per row. The state takes 512 + 16
# tokens.
OLMO_2KV = dataclasses.replace(OLMO, num_heads=2, row_heads=(2,))

LOWER_BOUND = None
EPS = 1e-5


def _inputs(rng, query_lens, seq_lens, geo=KIMI):
    """Random ragged batch; request 0 decodes, the rest prefill."""
    num_tokens = int(sum(query_lens))
    num_heads = geo.num_heads

    def bf16(shape):
        return jnp.asarray(
            rng.standard_normal(shape).astype(np.float32) * 0.5, dtype=jnp.bfloat16
        )

    return dict(
        mixed_qkv=bf16((num_tokens, geo.conv_dim)),
        raw_gate=bf16((num_tokens, num_heads * geo.head_k)),
        beta=bf16((num_tokens, num_heads)),
        output_gate=bf16((num_tokens, num_heads * geo.head_v)),
        conv_weight=bf16((geo.kernel_size, geo.conv_dim)),
        a_log=jnp.asarray(
            rng.standard_normal(num_heads).astype(np.float32), dtype=jnp.float32
        ),
        dt_bias=jnp.asarray(
            rng.standard_normal(num_heads * geo.head_k).astype(np.float32),
            dtype=jnp.float32,
        ),
        norm_weight=bf16((geo.head_v,)),
        query_start_loc=jnp.asarray([0] + list(np.cumsum(query_lens)), dtype=jnp.int32),
        seq_lens=jnp.asarray(seq_lens, dtype=jnp.int32),
    )


def _initial_states(rng, num_seqs, geo=KIMI):
    # The conv state holds past pre-convolution inputs: BF16 activations
    # widened to fp32, so every word's low half is zero. Arbitrary fp32 bits
    # would not survive the BF16 pool: TPU canonicalizes BF16 NaN payloads
    # and flushes BF16 denormals when it moves the pool, which would rewrite
    # the low half of about 1% of the words.
    conv = jnp.asarray(
        rng.standard_normal((num_seqs, geo.kernel_size - 1, geo.conv_dim)).astype(
            np.float32
        )
        * 0.5,
        dtype=jnp.bfloat16,
    ).astype(jnp.float32)
    ssm = jnp.asarray(
        rng.standard_normal((num_seqs, geo.num_heads, geo.head_k, geo.head_v)).astype(
            np.float32
        )
        * 0.1,
        dtype=jnp.float32,
    )
    return conv, ssm


def _raw(pool):
    """The pool's bytes, for exact before/after comparisons."""
    raw_dtype = jnp.uint16 if jnp.dtype(pool.dtype).itemsize == 2 else jnp.uint8
    return np.asarray(pool.view(raw_dtype))


def _conv_shards(conv, conv_shard_heads, geo):
    """Split flat (num_seqs, K - 1, conv_dim) conv states into rank-blocked
    head shards, each flattened."""
    num_seqs = conv.shape[0]
    if conv_shard_heads is None:
        return [conv.reshape(num_seqs, -1)]
    by_head = conv.reshape(num_seqs, geo.kernel_size - 1, 3, geo.num_heads, geo.head_k)
    return [
        by_head[:, :, :, start : start + conv_shard_heads].reshape(num_seqs, -1)
        for start in range(0, geo.num_heads, conv_shard_heads)
    ]


def _pack_pool(
    conv_init,
    ssm_init,
    block_ids,
    conv_shard_heads=None,
    pool_dtype=jnp.bfloat16,
    num_blocks=None,
    geo=KIMI,
):
    """Write the given states into the pool's state regions; the rest of the
    pool (including block 0 and the attention rows of every block) keeps its
    sentinel bytes."""
    rng = np.random.default_rng(99)
    num_blocks = geo.num_blocks if num_blocks is None else num_blocks
    layout = geo.layout
    # Keep the byte capacity fixed; typed scatter packs BF16/FP32 state.
    pool = jnp.asarray(
        rng.standard_normal(
            (num_blocks, geo.block_size, *geo.pool_row(pool_dtype))
        ).astype(np.float32),
        dtype=pool_dtype,
    )
    idx = jnp.asarray(block_ids, dtype=jnp.int32)
    if geo.head_v > WORDS_PER_GRANULE:
        assert conv_shard_heads is None
        return write_states(pool, ssm_init, conv_init, idx, split=1)

    chunks = _conv_shards(conv_init, conv_shard_heads, geo)
    capacity = geo.conv_region_rows * geo.lanes // len(chunks)
    chunks = [jnp.pad(c, ((0, 0), (0, capacity - c.shape[1]))) for c in chunks]
    conv_vals = jnp.concatenate(chunks, axis=1).reshape(
        len(block_ids), geo.conv_region_rows, geo.lanes
    )
    pool = pool_adapters.scatter_region(
        pool, conv_vals, idx, tok0=layout.ssm_tokens, ntok=layout.conv_tokens
    )

    ssm_rows = geo.num_heads * geo.head_k
    ssm_vals = ssm_init.reshape(len(block_ids), ssm_rows, geo.head_v)
    ssm_vals = jnp.pad(ssm_vals, ((0, 0), (0, geo.ssm_region_rows - ssm_rows), (0, 0)))
    pool = pool_adapters.scatter_region(
        pool, ssm_vals, idx, tok0=0, ntok=layout.ssm_tokens
    )
    return pool


def _unpack_pool(pool, block_ids, split=1, conv_shard_heads=None, geo=KIMI):
    idx = jnp.asarray(block_ids, dtype=jnp.int32)
    if geo.head_v > WORDS_PER_GRANULE:
        assert conv_shard_heads is None
        ssm, conv = read_states(
            pool,
            idx,
            split=split,
            recurrent_shape=(geo.num_heads, geo.head_k, geo.head_v),
            conv_shape=(geo.kernel_size - 1, geo.conv_dim),
        )
        return conv, ssm
    layout = geo.layout
    num_seqs = len(block_ids)
    conv = pool_adapters.gather_region(
        pool,
        idx,
        tok0=layout.ssm_tokens,
        ntok=layout.conv_tokens,
        out_dtype=jnp.float32,
        split=split,
    )
    taps = geo.kernel_size - 1
    if conv_shard_heads is None:
        conv = conv.reshape(num_seqs, -1)[:, : taps * geo.conv_dim]
    else:
        fragments = geo.num_heads // conv_shard_heads
        conv = conv.reshape(num_seqs, fragments, -1)
        live = taps * 3 * conv_shard_heads * geo.head_k
        conv = jnp.concatenate(
            [
                conv[:, i, :live].reshape(
                    num_seqs, taps, 3, conv_shard_heads, geo.head_k
                )
                for i in range(fragments)
            ],
            axis=3,
        )
    conv = conv.reshape(num_seqs, taps, geo.conv_dim)
    ssm = pool_adapters.gather_region(
        pool,
        idx,
        tok0=0,
        ntok=layout.ssm_tokens,
        out_dtype=jnp.float32,
        out_lanes=geo.head_v,
        split=split,
    )
    ssm = ssm[:, : geo.num_heads * geo.head_k, :].reshape(
        num_seqs, geo.num_heads, geo.head_k, geo.head_v
    )
    return conv, ssm


def _fused_kda_core_dense(inputs, conv_init, ssm_init, distribution, geo=KIMI):
    """The dense reference: the fused conv1d + GDN v3 core over
    null-slot-prepended dense buffers, exactly what the pooled op runs after
    gathering its regions (including the flat conv-state layout the kernel
    expects)."""
    num_seqs = inputs["seq_lens"].shape[0]
    conv_buf = jnp.concatenate([jnp.zeros_like(conv_init[:1]), conv_init], axis=0)
    ssm_buf = jnp.concatenate([jnp.zeros_like(ssm_init[:1]), ssm_init], axis=0)
    identity = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
    output, new_conv, new_ssm = _build_fused_core(
        LOWER_BOUND, EPS, beta_scale=geo.beta_scale
    )(
        inputs["mixed_qkv"],
        inputs["raw_gate"],
        inputs["beta"],
        inputs["output_gate"],
        conv_buf,
        ssm_buf,
        inputs["conv_weight"],
        inputs["a_log"],
        inputs["dt_bias"],
        inputs["norm_weight"],
        inputs["query_start_loc"],
        identity,
        inputs["seq_lens"],
        distribution,
    )
    return output, new_conv.reshape(conv_buf.shape), new_ssm


def _run_pooled(
    inputs,
    pool,
    block_ids,
    distribution,
    pool_block_tokens,
    conv_shard_heads=None,
    geo=KIMI,
):
    return _pooled_kda_core(
        inputs["mixed_qkv"],
        inputs["raw_gate"],
        inputs["beta"],
        inputs["output_gate"],
        pool,
        inputs["conv_weight"],
        inputs["a_log"],
        inputs["dt_bias"],
        inputs["norm_weight"],
        inputs["query_start_loc"],
        jnp.asarray(block_ids, dtype=jnp.int32),
        inputs["seq_lens"],
        distribution,
        lower_bound=LOWER_BOUND,
        eps=EPS,
        pool_block_tokens=pool_block_tokens,
        conv_shard_heads=conv_shard_heads,
        beta_scale=geo.beta_scale,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("query_lens", "seq_lens", "decode_end", "conv_shard_heads", "geo"),
    [
        # One decode with history, one fresh prefill, one continuation.
        ([1, 5, 3], [9, 5, 11], 1, None, KIMI),
        # Decode-only batch: the prefill segment is skipped entirely.
        ([1, 1], [4, 7], 2, None, KIMI),
        # Prefill-only, all fresh: no initial state is ever read.
        ([6, 2], [6, 2], 0, None, KIMI),
        # Stage-3 rank-blocked convolution fragments.
        ([1, 5, 3], [9, 5, 11], 1, 1, KIMI),
        # Value heads wider than key heads, and a beta scale.
        ([1, 5, 3], [9, 5, 11], 1, None, OLMO),
        ([1, 1], [4, 7], 2, None, OLMO),
        ([6, 2], [6, 2], 0, None, OLMO),
        ([1, 5, 3], [9, 5, 11], 1, None, OLMO_2KV),
        # Two decodes and two heads: a second tile slot on a second head.
        ([1, 1], [4, 7], 2, None, OLMO_2KV),
    ],
    ids=[
        "mixed",
        "decode-only",
        "prefill-fresh",
        "rank-blocked",
        "olmo-mixed",
        "olmo-decode-only",
        "olmo-prefill-fresh",
        "olmo-2kv-mixed",
        "olmo-2kv-decode-only",
    ],
)
def test_pooled_kda_matches_dense_bitwise(
    query_lens, seq_lens, decode_end, conv_shard_heads, geo
):
    _check_pooled_matches_dense(
        query_lens, seq_lens, decode_end, conv_shard_heads, jnp.bfloat16, geo
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("conv_shard_heads", "geo"),
    [(None, KIMI), (1, KIMI), (None, OLMO), (None, OLMO_2KV)],
    ids=["one-shard", "rank-blocked", "olmo", "olmo-2kv"],
)
def test_pooled_kda_fp8_pool_keeps_fp32_conv(conv_shard_heads, geo):
    """An fp8 KV pool changes the pool's packing, not the KDA state. Conv
    stays fp32 in the rows that block sizing and the Raiden manifest reserve
    for it, so it round-trips the pool bit for bit; OLMo's value heads, wider
    than 128, run in place on the fp8 pool's uint32 view."""
    _check_pooled_matches_dense(
        [1, 5, 3], [9, 5, 11], 1, conv_shard_heads, jnp.float8_e4m3fn, geo
    )


def _check_pooled_matches_dense(
    query_lens, seq_lens, decode_end, conv_shard_heads, pool_dtype, geo=KIMI
):
    num_seqs = len(query_lens)
    rng = np.random.default_rng(0)
    inputs = _inputs(rng, query_lens, seq_lens, geo)
    conv_init, ssm_init = _initial_states(rng, num_seqs, geo)
    distribution = jnp.asarray([decode_end, num_seqs, num_seqs], dtype=jnp.int32)
    block_ids = [1, 2, 3][:num_seqs]

    out_dense, conv_dense, ssm_dense = _fused_kda_core_dense(
        inputs, conv_init, ssm_init, distribution, geo
    )

    pool = _pack_pool(
        conv_init, ssm_init, block_ids, conv_shard_heads, pool_dtype, geo=geo
    )
    before = _raw(pool)
    out_pool, pool_after = _run_pooled(
        inputs,
        pool,
        block_ids,
        distribution,
        pool_block_tokens=geo.pool_block_tokens(pool_dtype),
        conv_shard_heads=conv_shard_heads,
        geo=geo,
    )

    # Same arithmetic on identical values, but compiled in a different graph
    # (gather-fed buffers instead of plain ones), so fusion can reassociate
    # the non-Pallas f32 sums: compare numerically, not bitwise.
    np.testing.assert_allclose(
        np.asarray(out_pool, np.float32),
        np.asarray(out_dense, np.float32),
        rtol=5e-2,
        atol=4e-3,
    )

    conv_back, ssm_back = _unpack_pool(
        pool_after, block_ids, conv_shard_heads=conv_shard_heads, geo=geo
    )
    # The conv state update is pure data movement: bitwise equal.
    np.testing.assert_array_equal(
        np.asarray(conv_back.view(jnp.uint32)),
        np.asarray(conv_dense[1:].view(jnp.uint32)),
    )
    np.testing.assert_allclose(
        np.asarray(ssm_back, np.float32),
        np.asarray(ssm_dense[1:], np.float32),
        rtol=1e-2,
        atol=5e-4,
    )

    # Everything outside the state regions is untouched: block 0, unlisted
    # blocks, and the attention token rows of the state blocks.
    assert pool_after.dtype == pool.dtype
    after = _raw(pool_after)
    for block in range(geo.num_blocks):
        if block not in block_ids:
            np.testing.assert_array_equal(after[block], before[block])
    region_end = geo.layout.required_tokens
    for block in block_ids:
        np.testing.assert_array_equal(
            after[block, region_end:], before[block, region_end:]
        )


@pytest.mark.parametrize(
    ("has_offsets", "checkpoint_shape", "message"),
    [
        pytest.param(
            False,
            (2, 6),
            "requires read offsets and checkpoint indices",
            id="missing-offsets",
        ),
        pytest.param(
            True,
            None,
            "requires read offsets and checkpoint indices",
            id="missing-checkpoints",
        ),
        pytest.param(
            False,
            None,
            "requires read offsets and checkpoint indices",
            id="missing-both",
        ),
        pytest.param(
            True,
            (1, 6),
            "checkpoint indices must match the verify window",
            id="wrong-request-count",
        ),
        pytest.param(
            True,
            (2, 5),
            "checkpoint indices must match the verify window",
            id="short-window",
        ),
        pytest.param(
            True,
            (2, 7),
            "checkpoint indices must match the verify window",
            id="long-window",
        ),
        pytest.param(
            True,
            (12,),
            "checkpoint indices must match the verify window",
            id="wrong-rank",
        ),
    ],
)
def test_pooled_kda_rejects_invalid_speculative_metadata(
    has_offsets, checkpoint_shape, message
):
    """Reject invalid verify metadata before pool access or TPU kernel dispatch."""
    inputs = _inputs(np.random.default_rng(0), [6, 6], [6, 6])
    pool = jnp.zeros((13, KIMI.block_size, *KIMI.pool_row()), dtype=jnp.bfloat16)
    offsets = jnp.zeros(13, dtype=jnp.int32) if has_offsets else None
    checkpoints = (
        jnp.ones(checkpoint_shape, dtype=jnp.int32)
        if checkpoint_shape is not None
        else None
    )
    distribution = jnp.asarray([2, 2, 2], dtype=jnp.int32)
    with pytest.raises(ValueError, match=message):
        _pooled_kda_core(
            **inputs,
            pool=pool,
            state_indices=jnp.asarray([1, 7], dtype=jnp.int32),
            distribution=distribution,
            window_distribution=distribution,
            slot_read_offsets=offsets,
            ckpt_indices=checkpoints,
            lower_bound=LOWER_BOUND,
            eps=EPS,
            pool_block_tokens=KIMI.pool_block_tokens(),
            num_spec_tokens=5,
        )


@pytest.mark.parametrize(
    "geo", [KIMI, OLMO, OLMO_2KV], ids=["kimi", "olmo", "olmo-2kv"]
)
def test_pooled_kda_rejects_oversized_state(geo):
    inputs = _inputs(np.random.default_rng(0), [2], [2], geo)
    rows = geo.layout.required_tokens - 1
    row = geo.pool_row()
    tiny_pool = jnp.zeros((2, rows, *row), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="exceed the pool block"):
        _run_pooled(
            inputs,
            tiny_pool,
            [1],
            jnp.asarray([0, 1, 1], dtype=jnp.int32),
            pool_block_tokens=dataclasses.replace(
                geo, block_size=rows
            ).pool_block_tokens(),
            geo=geo,
        )


@pytest.mark.parametrize("head_v", [256, 512], ids=["equal_wide", "wider_v"])
def test_pooled_kda_rejects_rank_blocked_conv_with_wide_value_heads(head_v):
    """The Stage-3 rank-blocked conv layout assumes equal key and value head
    widths of at most 128. With more than one shard, both unequal widths
    (512 vs 256) and equal wide widths (256 and 256) raise before the op
    touches the pool."""
    geo = dataclasses.replace(OLMO_2KV, head_v=head_v)
    inputs = _inputs(np.random.default_rng(0), [2], [2], geo)
    pool = jnp.zeros(
        (geo.num_blocks, geo.block_size, *geo.pool_row()),
        dtype=jnp.bfloat16,
    )
    with pytest.raises(NotImplementedError, match="equal key and value head"):
        _run_pooled(
            inputs,
            pool,
            [1],
            jnp.asarray([0, 1, 1], dtype=jnp.int32),
            pool_block_tokens=geo.pool_block_tokens(),
            conv_shard_heads=1,
            geo=geo,
        )


def test_pooled_kda_rejects_unaligned_wide_state_sizes():
    """A wide-head state whose conv region is not whole 512-byte granules
    (here 3 x 288 fp32 words) is rejected before the in-place path."""
    geo = dataclasses.replace(OLMO, head_k=16, head_v=256)
    inputs = _inputs(np.random.default_rng(0), [1], [4], geo)
    pool = jnp.zeros(
        (geo.num_blocks, geo.block_size, *geo.pool_row()), dtype=jnp.bfloat16
    )
    with pytest.raises(ValueError, match="granule-aligned state sizes"):
        _run_pooled(
            inputs,
            pool,
            [1],
            jnp.asarray([1, 1, 1], dtype=jnp.int32),
            pool_block_tokens=geo.pool_block_tokens(),
            geo=geo,
        )


@pytest.mark.parametrize(
    ("pool_shape", "split", "match"),
    [
        ((OLMO.num_blocks, OLMO.block_size, 1, 1, 256), 1, "expects packing axis"),
        ((OLMO.num_blocks, OLMO.block_size, 1, 2, 256), 2, "not divisible by split"),
    ],
    ids=["packing", "split"],
)
def test_in_place_pooled_kda_rejects_bad_pool_shapes(pool_shape, split, match):
    """The in-place path checks the pool's packing axis against its dtype and
    that the kernel block count divides into manager blocks."""
    inputs = _inputs(np.random.default_rng(0), [1], [4], OLMO)
    with pytest.raises(ValueError, match=match):
        kda_attention_op._run_in_place_pooled_kda(
            inputs["mixed_qkv"],
            inputs["raw_gate"],
            inputs["beta"],
            inputs["output_gate"],
            jnp.zeros(pool_shape, dtype=jnp.bfloat16),
            inputs["conv_weight"],
            inputs["a_log"],
            inputs["dt_bias"],
            inputs["norm_weight"],
            inputs["query_start_loc"],
            jnp.asarray([1], dtype=jnp.int32),
            inputs["seq_lens"],
            jnp.asarray([1, 1, 1], dtype=jnp.int32),
            manager_rows=OLMO.block_size * split,
            split=split,
            num_heads=OLMO.num_heads,
            head_k=OLMO.head_k,
            head_v=OLMO.head_v,
            conv_dtype=jnp.float32,
            lower_bound=LOWER_BOUND,
            eps=EPS,
            beta_scale=OLMO.beta_scale,
        )


class _GatherCalled(Exception):
    pass


@pytest.mark.parametrize(
    "geo", [OLMO, OLMO_2KV, KIMI], ids=["olmo", "olmo-2kv", "kimi"]
)
def test_pooled_kda_routes_wide_value_heads_in_place(monkeypatch, geo):
    """Value heads wider than 128 run in place and never call the gather/scatter
    adapters; narrower ones still gather."""
    calls = []
    in_place_result = object()

    def fake_in_place(*args, **kwargs):
        calls.append("in_place")
        return in_place_result

    def fake_gather(*args, **kwargs):
        calls.append("gather")
        raise _GatherCalled()

    monkeypatch.setattr(kda_attention_op, "_run_in_place_pooled_kda", fake_in_place)
    monkeypatch.setattr(kda_attention_op.pool_adapters, "gather_region", fake_gather)
    inputs = _inputs(np.random.default_rng(0), [1], [4], geo)
    pool = jnp.zeros(
        (geo.num_blocks, geo.block_size, *geo.pool_row()), dtype=jnp.bfloat16
    )

    def run():
        return _run_pooled(
            inputs,
            pool,
            [1],
            jnp.asarray([1, 1, 1], dtype=jnp.int32),
            pool_block_tokens=geo.pool_block_tokens(),
            geo=geo,
        )

    if geo.head_v > WORDS_PER_GRANULE:
        assert run() is in_place_result
        assert calls == ["in_place"]
    else:
        with pytest.raises(_GatherCalled):
            run()
        assert calls == ["gather"]


def test_pooled_kda_rejects_speculative_decoding_with_wide_value_heads():
    """The in-place path for value heads wider than 128 has no speculative
    decoding support yet; it raises before it touches the pool."""
    inputs = _inputs(np.random.default_rng(0), [2, 2], [2, 2], OLMO)
    pool = jnp.zeros(
        (OLMO.num_blocks, OLMO.block_size, *OLMO.pool_row()), dtype=jnp.bfloat16
    )
    distribution = jnp.asarray([2, 2, 2], dtype=jnp.int32)
    with pytest.raises(NotImplementedError, match="Speculative decoding"):
        _pooled_kda_core(
            **inputs,
            pool=pool,
            state_indices=jnp.asarray([1, 3], dtype=jnp.int32),
            distribution=distribution,
            window_distribution=distribution,
            slot_read_offsets=jnp.zeros(OLMO.num_blocks, dtype=jnp.int32),
            ckpt_indices=jnp.asarray([[1, 2], [3, 4]], dtype=jnp.int32),
            lower_bound=LOWER_BOUND,
            eps=EPS,
            pool_block_tokens=OLMO.pool_block_tokens(),
            num_spec_tokens=1,
            beta_scale=OLMO.beta_scale,
        )


@pytest.mark.parametrize("row", [(512,), (1, 1, 2, 256)], ids=["3d", "6d"])
def test_pooled_kda_rejects_unknown_pool_rank(row):
    """Only the 4-D MLA and 5-D RPA pools say how many tokens a row holds."""
    inputs = _inputs(np.random.default_rng(0), [2], [2], OLMO)
    pool = jnp.zeros((OLMO.num_blocks, OLMO.block_size, *row), jnp.bfloat16)
    with pytest.raises(ValueError, match="4-D MLA or 5-D RPA pool"):
        _run_pooled(
            inputs,
            pool,
            [1],
            jnp.asarray([0, 1, 1], dtype=jnp.int32),
            pool_block_tokens=OLMO.pool_block_tokens(),
            geo=OLMO,
        )


def _builder_vllm_config(layout):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=544, get_resolved_kv_cache_layout=lambda: layout
        )
    )


def test_build_pooled_op_rejects_the_hnd_kv_layout(monkeypatch):
    """The HND layout puts tokens on the pool's last axis, which the region
    math would misread, so the op raises at trace time instead."""
    built = {}

    class _FakeJaxOp:
        def __init__(self, name, fn, donate_argnums):
            built.update(fn=fn)

        def register_fake(self, fn):
            pass

    def fake_core(*args, **kwargs):
        raise AssertionError("the HND layout must be rejected before the core")

    monkeypatch.setattr(kda_attention_op.pallas, "jax_op", _FakeJaxOp)
    monkeypatch.setattr(kda_attention_op, "_pooled_kda_core", fake_core)
    monkeypatch.setattr(
        kda_attention_op.tpu_envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", False
    )
    kda_attention_op.build_kimi_pooled_kda_op(
        "model.layers.0.mixer",
        lower_bound=None,
        eps=EPS,
        vllm_config=_builder_vllm_config(VllmKVCacheLayout.LBHNC),
    )
    with pytest.raises(NotImplementedError, match="HND KV cache layout"):
        built["fn"](*[None] * 13)


@pytest.mark.parametrize(
    ("beta_scale", "suffix"), [(1.0, ""), (2.0, "_beta2"), (0.5, "_beta0p5")]
)
def test_build_pooled_op_forwards_beta_scale(monkeypatch, beta_scale, suffix):
    """The builder passes beta_scale to the core, and a scale other than 1
    goes in the op name: vLLM's compile cache is keyed on the op name, not
    the op body."""
    built = {}

    class _FakeJaxOp:
        def __init__(self, name, fn, donate_argnums):
            built.update(name=name, fn=fn)

        def register_fake(self, fn):
            pass

    def fake_core(*args, **kwargs):
        built.update(core_kwargs=kwargs)
        return None, None

    monkeypatch.setattr(kda_attention_op.pallas, "jax_op", _FakeJaxOp)
    monkeypatch.setattr(kda_attention_op, "_pooled_kda_core", fake_core)
    monkeypatch.setattr(
        kda_attention_op.tpu_envs, "TPU_USE_RAIDEN_KV_CACHE_MANAGER", False
    )
    vllm_config = _builder_vllm_config(VllmKVCacheLayout.LBNHC)
    kda_attention_op.build_kimi_pooled_kda_op(
        "model.layers.0.mixer",
        lower_bound=None,
        eps=EPS,
        vllm_config=vllm_config,
        beta_scale=beta_scale,
    )

    assert built["name"] == (
        "pallas::kimi_pooled_kda_fused_model_layers_0_mixer_conv_float32" + suffix
    )
    built["fn"](*[None] * 13)
    assert built["core_kwargs"]["beta_scale"] == beta_scale
    assert built["core_kwargs"]["pool_block_tokens"] == 544


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "geo", [KIMI, OLMO, OLMO_2KV], ids=["kimi", "olmo", "olmo-2kv"]
)
def test_pooled_kda_manager_block_split(geo):
    """Manager ids on a pool born at kernel-block granularity (split > 1).

    A backend with a fixed kernel block size splits each manager block into
    `split` consecutive pool blocks of `geo.split_rows` rows (a single row
    for Kimi), so manager block m is kernel blocks [m*split, (m+1)*split)
    and the op must remap the manager ids (gather_region's split branch,
    state_indices * split + kb, for Kimi; a free manager-block reshape of the
    pool for the in-place OLMo path). The split pool is a byte-identical
    reshape of the split=1 pool, so both paths must agree.
    """
    query_lens, seq_lens, decode_end = [1, 5, 3], [9, 5, 11], 1
    num_seqs = len(query_lens)
    rng = np.random.default_rng(0)
    inputs = _inputs(rng, query_lens, seq_lens, geo)
    conv_init, ssm_init = _initial_states(rng, num_seqs, geo)
    distribution = jnp.asarray([decode_end, num_seqs, num_seqs], dtype=jnp.int32)
    block_ids = [1, 2, 3][:num_seqs]
    pool_block_tokens = geo.pool_block_tokens()

    pool = _pack_pool(conv_init, ssm_init, block_ids, geo=geo)
    pool_shape = pool.shape
    seed = np.asarray(pool.view(jnp.uint16))
    split = geo.block_size // geo.split_rows
    pool_split = pool.copy().reshape(
        geo.num_blocks * split, geo.split_rows, *geo.pool_row()
    )
    out_ref, pool_ref = _run_pooled(
        inputs,
        pool,
        block_ids,
        distribution,
        pool_block_tokens=pool_block_tokens,
        geo=geo,
    )

    out_split, pool_split_after = _run_pooled(
        inputs,
        pool_split,
        block_ids,
        distribution,
        pool_block_tokens=pool_block_tokens,
        geo=geo,
    )

    np.testing.assert_allclose(
        np.asarray(out_split, np.float32),
        np.asarray(out_ref, np.float32),
        rtol=5e-2,
        atol=4e-3,
    )

    # Unpack both pools through the same layout helpers the op's byte layout
    # matches — raw byte views of the f32 region hit NaN bit patterns that
    # poison allclose. Conv is pure data movement (bitwise); the ssm state
    # went through the same arithmetic in a different XLA graph, so compare
    # numerically.
    conv_split, ssm_split = _unpack_pool(
        pool_split_after, block_ids, split=split, geo=geo
    )
    conv_ref, ssm_ref = _unpack_pool(pool_ref, block_ids, geo=geo)
    np.testing.assert_array_equal(
        np.asarray(conv_split.view(jnp.uint32)), np.asarray(conv_ref.view(jnp.uint32))
    )
    np.testing.assert_allclose(
        np.asarray(ssm_split, np.float32),
        np.asarray(ssm_ref, np.float32),
        rtol=1e-2,
        atol=5e-4,
    )

    # Kernel blocks outside the batch's manager blocks keep their seed
    # bytes exactly.
    after = np.asarray(pool_split_after.view(jnp.uint16)).reshape(pool_shape)
    for block in range(geo.num_blocks):
        if block not in block_ids:
            np.testing.assert_array_equal(after[block], seed[block])


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "geo", [KIMI, OLMO, OLMO_2KV], ids=["kimi", "olmo", "olmo-2kv"]
)
def test_pooled_kda_multistep_state_evolution(geo):
    """State must round-trip the pool across a chunked prefill and decodes.

    One request: two prefill chunks followed by three decode steps. The dense
    path threads its buffers; the pooled path threads only the pool, so every
    step's state goes through the pool (gather/scatter for Kimi, in place for
    OLMo). Outputs are compared per step and the final states at the end.
    """
    rng = np.random.default_rng(0)
    steps = [
        (128, 128, 0),
        (96, 224, 0),
        (1, 225, 1),
        (1, 226, 1),
        (1, 227, 1),
    ]  # (query_len, seq_len_after, decode_end)

    conv_init, ssm_init = _initial_states(rng, 1, geo)
    # Dense: null slot 0 + the request's slot 1, threaded across steps.
    conv_buf = jnp.concatenate([jnp.zeros_like(conv_init[:1]), conv_init], axis=0)
    ssm_buf = jnp.concatenate([jnp.zeros_like(ssm_init[:1]), ssm_init], axis=0)
    # Pooled: the request's state lives in pool block 1.
    pool = _pack_pool(conv_init, ssm_init, [1], geo=geo)

    for step_idx, (query_len, seq_len, decode_end) in enumerate(steps):
        inputs = _inputs(rng, [query_len], [seq_len], geo)
        distribution = jnp.asarray([decode_end, 1, 1], dtype=jnp.int32)

        out_dense, conv_buf, ssm_buf = _fused_kda_core_dense(
            inputs, conv_buf[1:], ssm_buf[1:], distribution, geo
        )
        out_pool, pool = _run_pooled(
            inputs,
            pool,
            [1],
            distribution,
            pool_block_tokens=geo.pool_block_tokens(),
            geo=geo,
        )

        np.testing.assert_allclose(
            np.asarray(out_pool, np.float32),
            np.asarray(out_dense, np.float32),
            rtol=5e-2,
            atol=4e-3,
            err_msg=f"output diverged at step {step_idx} {steps[step_idx]}",
        )

    conv_back, ssm_back = _unpack_pool(pool, [1], geo=geo)
    # Conv state is pure data movement through the seam: bitwise equal.
    np.testing.assert_array_equal(
        np.asarray(conv_back.view(jnp.uint32)),
        np.asarray(conv_buf[1:].view(jnp.uint32)),
    )
    np.testing.assert_allclose(
        np.asarray(ssm_back, np.float32),
        np.asarray(ssm_buf[1:], np.float32),
        rtol=1e-2,
        atol=5e-4,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, KIMI.block_size])
@pytest.mark.parametrize("seed", [0, 17])
@pytest.mark.parametrize(
    "pool_dtype", [jnp.bfloat16, jnp.float8_e4m3fn], ids=["bf16", "fp8"]
)
def test_pooled_kda_speculative_checkpoints(split, seed, pool_dtype):
    """Noncontiguous blocks, ragged windows, rollback and padded requests.

    The dense window is the oracle; compare every checkpoint, not just the
    final output, while repeatedly selecting a different accepted prefix.
    """
    rng = np.random.default_rng(seed)
    window, num_reqs = 6, 3
    live_states = 2 * window
    num_blocks = live_states + 2
    physical = rng.permutation(np.arange(1, live_states + 1)).reshape(2, window)
    ckpts = jnp.asarray(np.vstack([physical, np.zeros(window, np.int32)]), jnp.int32)
    state_ids = ckpts[:, 0]
    conv, ssm = _initial_states(rng, live_states + 1)
    conv = conv.at[-1].set(0)
    ssm = ssm.at[-1].set(0)
    pool = _pack_pool(
        conv,
        ssm,
        [*physical.reshape(-1), 0],
        num_blocks=num_blocks,
        pool_dtype=pool_dtype,
    )
    pack = pool.shape[2]
    sentinel = np.asarray(pool[-1].view(jnp.uint8)).copy()
    pool = pool.reshape(num_blocks * split, KIMI.block_size // split, pack, KIMI.lanes)
    conv_buf = jnp.concatenate(
        [conv[-1:], conv[:-1], jnp.repeat(conv[-1:], window, axis=0)]
    )
    ssm_buf = jnp.concatenate(
        [ssm[-1:], ssm[:-1], jnp.repeat(ssm[-1:], window, axis=0)]
    )
    identity = 1 + jnp.arange(num_reqs, dtype=jnp.int32) * window
    steps = [
        # Pure prefill must only seed checkpoint zero.
        ([8, 7, 0], [8, 7, 0], 0, [0, 0, 0]),
        ([6, 3, 0], [14, 10, 0], 2, [0, 0, 0]),
        # Resume independently from last and intermediate checkpoints.
        ([6, 1, 0], [20, 9, 0], 2, [5, 1, 0]),
        ([1, 6, 0], [16, 14, 0], 2, [0, 0, 0]),
        # Mixed verify + continuation prefill.
        ([6, 9, 0], [22, 23, 0], 1, [0, 4, 0]),
    ]
    for lengths, seq_lens, window_end, offsets in steps:
        inputs = _inputs(rng, lengths, seq_lens)
        distribution = jnp.asarray([window_end, 2, 2], jnp.int32)
        pool_offsets = (
            jnp.zeros(num_blocks, jnp.int32).at[state_ids].set(jnp.asarray(offsets))
        )
        dense_offsets = (
            jnp.zeros(num_reqs * window + 1, jnp.int32)
            .at[identity]
            .set(jnp.asarray(offsets))
        )
        out_ref, conv_buf, ssm_buf = _build_fused_core(-5.0, EPS, window - 1)(
            inputs["mixed_qkv"],
            inputs["raw_gate"],
            inputs["beta"],
            inputs["output_gate"],
            conv_buf,
            ssm_buf,
            inputs["conv_weight"],
            inputs["a_log"],
            inputs["dt_bias"],
            inputs["norm_weight"],
            inputs["query_start_loc"],
            identity,
            inputs["seq_lens"],
            distribution,
            distribution,
            dense_offsets,
        )
        out, pool = _pooled_kda_core(
            inputs["mixed_qkv"],
            inputs["raw_gate"],
            inputs["beta"],
            inputs["output_gate"],
            pool,
            inputs["conv_weight"],
            inputs["a_log"],
            inputs["dt_bias"],
            inputs["norm_weight"],
            inputs["query_start_loc"],
            state_ids,
            inputs["seq_lens"],
            distribution,
            distribution,
            pool_offsets,
            ckpts,
            lower_bound=-5.0,
            eps=EPS,
            pool_block_tokens=KIMI.block_size * pack,
            num_spec_tokens=window - 1,
        )
        np.testing.assert_allclose(
            np.asarray(out, np.float32),
            np.asarray(out_ref, np.float32),
            rtol=5e-2,
            atol=4e-3,
        )
        actual_conv, actual_ssm = _unpack_pool(
            pool, list(physical.reshape(-1)), split=split
        )
        np.testing.assert_array_equal(
            np.asarray(actual_conv.view(jnp.uint16)),
            np.asarray(
                conv_buf[1 : live_states + 1]
                .reshape(actual_conv.shape)
                .view(jnp.uint16)
            ),
        )
        np.testing.assert_allclose(
            np.asarray(actual_ssm),
            np.asarray(ssm_buf[1 : live_states + 1]),
            rtol=1e-2,
            atol=5e-4,
        )
        restored = pool.reshape(num_blocks, KIMI.block_size, pack, KIMI.lanes)
        np.testing.assert_array_equal(
            np.asarray(restored[-1].view(jnp.uint8)), sentinel
        )
