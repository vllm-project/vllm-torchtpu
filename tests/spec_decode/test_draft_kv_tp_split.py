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
"""DSpark draft KV under kv_rank_partitions (MiniMax-M3 decode DP attention,
DCP 1): `dflash.draft_kv_tp_split` keeps the draft tensor parallel over
every request at engine block ids, with each draft KV head's tokens split
over its TP ranks by `cp_draft_attention` (pages of block_size / split
tokens). Policy, page geometry and bytes, and the pair's write + attention
(interpret mode) against dense sliding-window attention."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from vllm.v1.kv_cache_interface import FullAttentionSpec  # noqa: E402

from vllm_torchtpu.layers.adapter import cp_draft_attention as cda  # noqa: E402
from vllm_torchtpu.layers.adapter.attention import (  # noqa: E402
    PallasAttentionBackend,
)
from vllm_torchtpu.runner.kv_cache_manager import (  # noqa: E402
    dcp_replicated_page_tokens,
)
from vllm_torchtpu.spec_decode.dflash import (  # noqa: E402
    _kv_packing,
    draft_kv_tp_split,
)

FP8 = torch.float8_e4m3fn
# MiniMax-M3.1 DSpark draft on the TP8 decode: 4 KV heads, head_dim 128,
# fp8 KV, window 4096, engine block 128.
SERVED = dict(
    kv_rank_partitions=8,
    dcp=1,
    tp=8,
    kv_heads=4,
    block_size=128,
    kv_packing=4,
    sliding_window=4096,
    opted_in=True,
    mode="auto",
)


def test_split_policy():
    assert _kv_packing(FP8) == 4
    assert draft_kv_tp_split(**SERVED) == 4  # 2 head ranks x 2 blocks a page
    assert draft_kv_tp_split(**{**SERVED, "mode": "sharded"}) == 4
    # Off: no partitions (default), DCP (the DCP-sharded draft instead), an
    # explicit replicated draft KV, no window, a drafter that did not opt in.
    for off in (
        {"kv_rank_partitions": 0},
        {"kv_rank_partitions": 1},
        {"dcp": 8},
        {"mode": "replicated"},
        {"sliding_window": None},
        {"opted_in": False},
        {"tp": 2},  # 2 KV heads per rank: not one head per rank
        {"tp": 6},
        {"block_size": 2},
    ):
        assert draft_kv_tp_split(**{**SERVED, **off}) == 0, off
    # One rank per head (TP 4): no exchange, the split only fills words.
    assert draft_kv_tp_split(**{**SERVED, "tp": 4}) == 2
    # bf16 KV: 2 entries a word, a page holds one block.
    assert draft_kv_tp_split(**{**SERVED, "kv_packing": 2}) == 2


def _attn_module(split):
    impl = SimpleNamespace(
        sharded_draft_dcp=None if split is None else {"dcp": split},
        kv_replicated_over_dcp=split is not None,
    )
    return SimpleNamespace(impl=impl)


def _config(dcp):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp)
    )


def test_page_tokens():
    # kv_rank_partitions split 4 at DCP 1: 32-token pages of the 128 block.
    assert dcp_replicated_page_tokens(_attn_module(4), 128, _config(1)) == 32
    # Served DCP 8 sharded draft: unchanged, block_size pages.
    assert dcp_replicated_page_tokens(_attn_module(8), 128, _config(8)) == 128
    # Not sharded: block_size at DCP 1, the whole logical block under DCP.
    assert dcp_replicated_page_tokens(_attn_module(None), 128, _config(1)) == 128
    impl = SimpleNamespace(sharded_draft_dcp=None, kv_replicated_over_dcp=True)
    module = SimpleNamespace(impl=impl)
    assert dcp_replicated_page_tokens(module, 128, _config(8)) == 1024


def test_page_geometry_and_bytes():
    """Per rank and engine block of one draft layer: plain TP holds one fp8
    KV head padded to a 32-bit word (K, V, 2 zeros: 64 KiB); the split holds
    half the head's tokens in whole words (16 KiB), 4x less. The spec's
    unpadded bytes equal the page (vLLM asserts padded >= unpadded)."""
    split, head_ranks, block, d = 4, 2, 128, 128
    page_tokens = block // split
    kv_heads = split // head_ranks
    plain = PallasAttentionBackend.get_kv_cache_page_size_bytes(block, 1, d, FP8)
    page = PallasAttentionBackend.get_kv_cache_page_size_bytes(
        page_tokens, kv_heads, d, FP8
    )
    assert plain == 64 * 1024 and page == 16 * 1024
    shape = PallasAttentionBackend.get_kv_cache_shape(10, page_tokens, kv_heads, d, FP8)
    assert tuple(shape) == (10, 32, 1, 4, 128)
    assert cda._halves(tuple(shape[1:]), split // head_ranks) == 2
    spec = FullAttentionSpec(
        block_size=block,
        num_kv_heads=kv_heads,
        head_size=d,
        dtype=FP8,
        page_size_padded=page,
        state_content_bytes=page // (kv_heads * block),
        sliding_window=4096,
    )
    assert spec.page_size_bytes == page == spec.real_page_size_bytes
    # Engine-wide draft bytes per token (5 layers, 8 ranks hold every block):
    # plain TP 20 KiB, split 5 KiB (= the 4 heads stored once, as DCP 8).
    assert 5 * 8 * plain // block == 20480
    assert 5 * 8 * page // block == 5120


D, HEADS, Q_BLOCK, WINDOW = 128, 4, 7, 256
SPLIT, HEAD_RANKS, BLOCK, PPR, PARTS = 4, 2, 128, 16, 8
K_SCALE, V_SCALE = 0.05, 0.04


def _round_trip(x, scale):
    return (x.astype(jnp.float32) / scale).astype(jnp.float8_e4m3fn).astype(
        jnp.float32
    ) * scale


def _reference(q, k_ctx, v_ctx, k_blk, v_blk, ctx):
    """Dense sliding-window attention of each request's query block over
    its cached context (fp8-rounded) and the block itself (non-causal)."""
    outs = []
    start = 0
    for r, n in enumerate(ctx):
        qr = q[r * Q_BLOCK : (r + 1) * Q_BLOCK].astype(jnp.float32)
        kc = _round_trip(k_ctx[start : start + n, 0], K_SCALE)
        vc = _round_trip(v_ctx[start : start + n, 0], V_SCALE)
        kb = _round_trip(k_blk[r * Q_BLOCK : (r + 1) * Q_BLOCK, 0], K_SCALE)
        vb = _round_trip(v_blk[r * Q_BLOCK : (r + 1) * Q_BLOCK, 0], V_SCALE)
        k = jnp.concatenate([kc, kb])
        v = jnp.concatenate([vc, vb])
        q_pos = n + jnp.arange(Q_BLOCK)
        k_pos = jnp.concatenate([jnp.arange(n), n + jnp.arange(Q_BLOCK)])
        cached = k_pos < n
        visible = jnp.where(
            cached[None, :], q_pos[:, None] - k_pos[None, :] < WINDOW, True
        )
        s = jnp.einsum("qhd,kd->qhk", qr, k) / np.sqrt(D)
        s = jnp.where(visible[:, None, :], s, -jnp.inf)
        outs.append(jnp.einsum("qhk,kd->qhd", jax.nn.softmax(s, axis=-1), v))
        start += n
    return jnp.concatenate(outs)


def test_pair_write_and_attend_matches_dense():
    """Two requests owned by different ranks (global block ids of their
    owner's partition, as the partitioned block pool hands out): each rank
    of a KV head's pair writes its 32-token blocks into pages at the
    engine's block ids, attends what it holds, and the LSE merge of the
    pair plus the block equals dense attention (`forward_with_dcp`)."""
    rng = np.random.default_rng(0)
    ctx = [300, 37]
    owners = [3, 6]
    num_blocks = PARTS * PPR
    cols = -(-(max(ctx) + Q_BLOCK) // BLOCK)
    tables = np.zeros((len(ctx), cols), np.int32)
    for r, owner in enumerate(owners):
        tables[r] = owner * PPR + rng.permutation(PPR)[:cols]
    tables = jnp.asarray(tables)
    n_ctx = sum(ctx)
    k_ctx = jnp.asarray(rng.standard_normal((n_ctx, 1, D)), jnp.bfloat16)
    v_ctx = jnp.asarray(rng.standard_normal((n_ctx, 1, D)), jnp.bfloat16)
    cu_ctx = jnp.asarray(np.concatenate([[0], np.cumsum(ctx)]), jnp.int32)
    n_q = len(ctx) * Q_BLOCK
    q = jnp.asarray(rng.standard_normal((n_q, HEADS, D)), jnp.bfloat16)
    k_blk = jnp.asarray(rng.standard_normal((n_q, 1, D)), jnp.bfloat16)
    v_blk = jnp.asarray(rng.standard_normal((n_q, 1, D)), jnp.bfloat16)
    cu_q = jnp.asarray(np.arange(len(ctx) + 1) * Q_BLOCK, jnp.int32)
    seq_q = jnp.asarray(np.asarray(ctx) + Q_BLOCK, jnp.int32)
    shape = tuple(
        PallasAttentionBackend.get_kv_cache_shape(
            num_blocks, BLOCK // SPLIT, SPLIT // HEAD_RANKS, D, FP8
        )
    )
    partials, written = [], []
    for rank in range(HEAD_RANKS):
        cache = jnp.zeros(shape, jnp.float8_e4m3fn)
        cache = cda.write_kv(
            cache,
            k_ctx,
            v_ctx,
            jnp.asarray(ctx, jnp.int32),
            tables,
            cu_ctx,
            dcp=SPLIT,
            head_ranks=HEAD_RANKS,
            rank=jnp.int32(rank),
            k_scale=K_SCALE,
            v_scale=V_SCALE,
            interpret=True,
        )
        bits = np.asarray(jax.lax.bitcast_convert_type(cache, jnp.uint8))
        used = np.nonzero(bits.reshape(num_blocks, -1).any(axis=1))[0]
        written.append(set(int(b) for b in used))
        partials.append(
            cda.attend_cached(
                q,
                cache,
                seq_q,
                tables,
                cu_q,
                head_ranks=HEAD_RANKS,
                max_query_len=Q_BLOCK,
                sliding_window=WINDOW,
                sm_scale=1 / np.sqrt(D),
                dcp=SPLIT,
                rank=jnp.int32(rank),
                k_scale=K_SCALE,
                v_scale=V_SCALE,
                interpret=True,
                uniform_blocks=True,
            )
        )
    # Block ids: only pages of the requests' own (owner partition) blocks,
    # the same engine ids on both ranks of the pair.
    allowed = set(np.asarray(tables).ravel().tolist())
    for rank_pages in written:
        assert rank_pages and rank_pages <= allowed
        for b in rank_pages:
            assert b // PPR in owners
    (o0, l0), (o1, l1) = partials
    ctx_out, ctx_lse = cda.merge(o0, l0, o1, l1)
    kb = _round_trip(k_blk, K_SCALE).astype(jnp.bfloat16)
    vb = _round_trip(v_blk, V_SCALE).astype(jnp.bfloat16)
    blk_out, blk_lse = cda.attend_block(
        q,
        kb,
        vb,
        seq_q,
        cu_q,
        max_query_len=Q_BLOCK,
        sm_scale=1 / np.sqrt(D),
        causal=False,
        uniform_blocks=True,
    )
    got = cda.merge(ctx_out.astype(blk_out.dtype), ctx_lse, blk_out, blk_lse)[0]
    want = _reference(q, k_ctx, v_ctx, k_blk, v_blk, ctx)
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want, np.float32), atol=3e-2, rtol=3e-2
    )
