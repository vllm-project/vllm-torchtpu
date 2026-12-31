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
"""Unit tests for Context-Parallel Global KV-Head Decode (CP-KV)."""

from __future__ import annotations

import math

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.layers.core.cp_global_kv import (
    DEFAULT_CP_GLOBAL_KV_MIN_SEQ_LEN,
    CPGlobalKVConfig,
    compute_kv_replica_factor,
    cp_global_kv_decode_step,
    cp_local_kv_len,
    kv_replica_group_ranks,
    local_paged_decode_attention,
    online_softmax_merge_partials,
    resolve_cp_global_kv_size,
    shard_block_tables_for_rank,
)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    return float(
        torch.dot(af, bf) / (torch.linalg.norm(af) * torch.linalg.norm(bf) + 1e-12)
    )


def _replicated_paged_decode_baseline(
    query_shards: list[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    kv_head_idx: int = 0,
) -> list[torch.Tensor]:
    """Standard TP replicated-KV decode: each rank reads all KV blocks."""
    out_dtype = query_shards[0].dtype
    results = []
    for q_r in query_shards:
        out_r, _ = local_paged_decode_attention(
            q_r,
            k_cache,
            v_cache,
            block_tables,
            seq_lens,
            scale=scale,
            kv_head_idx=kv_head_idx,
        )
        results.append(out_r.to(out_dtype))
    return results


@pytest.mark.parametrize(
    "total_kv,tp_size,expected",
    [
        (4, 8, 2),  # Gemma 4 31B Dense global attention
        (2, 8, 4),  # Gemma 4 26B MoE global attention
        (1, 8, 8),  # MQA on TP8
        (8, 8, 1),  # Gemma 4 26B local SWA (no replication)
        (16, 8, 1),  # Gemma 4 31B local SWA (no replication)
        (3, 8, 1),  # Non-divisible
        (4, 1, 1),  # TP=1
        (0, 8, 1),  # Invalid
    ],
)
def test_compute_kv_replica_factor(total_kv, tp_size, expected):
    assert compute_kv_replica_factor(total_kv, tp_size) == expected


def test_resolve_cp_global_kv_size_gating():
    cfg_on = CPGlobalKVConfig(enabled=True, min_seq_len=2048)
    cfg_off = CPGlobalKVConfig(enabled=False, min_seq_len=2048)

    # Disabled flag stays on replicated path.
    assert (
        resolve_cp_global_kv_size(
            4, 8, sliding_window=None, max_seq_len=32768, config=cfg_off
        )
        == 1
    )
    # Gemma 4 31B Dense global vs local SWA.
    assert (
        resolve_cp_global_kv_size(
            4, 8, sliding_window=None, max_seq_len=32768, config=cfg_on
        )
        == 2
    )
    assert (
        resolve_cp_global_kv_size(
            4, 8, sliding_window=1024, max_seq_len=32768, config=cfg_on
        )
        == 1
    )
    # Gemma 4 26B MoE global vs local SWA.
    assert (
        resolve_cp_global_kv_size(
            2, 8, sliding_window=None, max_seq_len=2048, config=cfg_on
        )
        == 4
    )
    # Short-context gating keeps replicated fast path below min_seq_len.
    assert (
        resolve_cp_global_kv_size(
            2, 8, sliding_window=None, max_seq_len=1024, config=cfg_on
        )
        == 1
    )
    # Unknown max_seq_len falls back to geometry check when enabled.
    assert (
        resolve_cp_global_kv_size(
            2, 8, sliding_window=None, max_seq_len=None, config=cfg_on
        )
        == 4
    )


def test_kv_replica_group_ranks():
    assert kv_replica_group_ranks(0, 8, 2) == (0, (0, 1))
    assert kv_replica_group_ranks(3, 8, 2) == (1, (2, 3))
    assert kv_replica_group_ranks(6, 8, 4) == (2, (4, 5, 6, 7))
    with pytest.raises(ValueError):
        kv_replica_group_ranks(0, 8, 3)
    with pytest.raises(ValueError):
        kv_replica_group_ranks(8, 8, 2)


@pytest.mark.parametrize("block_size", [16, 128])
@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_cp_local_kv_len_partition_invariant(block_size, cp_size):
    for seq_len in (
        0,
        1,
        block_size - 1,
        block_size,
        block_size + 1,
        cp_size * block_size - 1,
        cp_size * block_size,
        cp_size * block_size + 1,
        2 * cp_size * block_size + 17,
    ):
        parts = [
            cp_local_kv_len(seq_len, block_size, cp_size, r) for r in range(cp_size)
        ]
        assert sum(parts) == seq_len
        if 0 < seq_len < block_size:
            assert parts[0] == seq_len
            assert all(p == 0 for p in parts[1:])


def test_online_softmax_merge_handles_empty_nan_shards():
    o0 = torch.tensor([[[1.0, -2.0, 3.0]]])
    lse0 = torch.tensor([[2.5]])
    o_empty = torch.full_like(o0, float("nan"))
    lse_empty = torch.tensor([[float("-inf")]])

    merged_out, merged_lse = online_softmax_merge_partials(
        [o0, o_empty, o_empty], [lse0, lse_empty, lse_empty]
    )
    torch.testing.assert_close(merged_out, o0)
    torch.testing.assert_close(merged_lse, lse0)


@pytest.mark.parametrize("cp_size,h_local", [(2, 4), (4, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "seq_lens_list",
    [
        # Short sequences: seq_len < block_size (empty shards on ranks 1..R-1).
        [1, 5, 15],
        # Exact and off-by-one block boundaries.
        [16, 17, 31, 32, 33],
        # Mixed batch: empty shard + partial block + multi-super-page.
        [3, 16, 25, 64, 99, 145],
    ],
)
def test_cp_global_kv_decode_exact_equivalence(cp_size, h_local, dtype, seq_lens_list):
    torch.manual_seed(2026)
    block_size = 16
    head_dim = 64
    scale = 1.0 / math.sqrt(head_dim)
    batch_size = len(seq_lens_list)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
    max_blocks = max((s + block_size - 1) // block_size for s in seq_lens_list)
    num_blocks = batch_size * max_blocks + 7

    # Random non-contiguous physical block assignments.
    perm = torch.randperm(num_blocks, dtype=torch.int32)
    block_tables = perm[: batch_size * max_blocks].reshape(batch_size, max_blocks)

    k_cache = torch.randn(num_blocks, block_size, 1, head_dim, dtype=dtype)
    v_cache = torch.randn(num_blocks, block_size, 1, head_dim, dtype=dtype)
    query_shards = [
        torch.randn(batch_size, h_local, head_dim, dtype=dtype) for _ in range(cp_size)
    ]

    ref_shards = _replicated_paged_decode_baseline(
        query_shards, k_cache, v_cache, block_tables, seq_lens, scale=scale
    )
    cp_shards = cp_global_kv_decode_step(
        query_shards, k_cache, v_cache, block_tables, seq_lens, scale=scale
    )

    assert len(cp_shards) == cp_size
    for r in range(cp_size):
        ref_r = ref_shards[r]
        cp_r = cp_shards[r]
        assert cp_r.shape == ref_r.shape
        assert cp_r.dtype == dtype
        max_abs = float(torch.max(torch.abs(cp_r.float() - ref_r.float())).item())
        cos = _cosine_sim(cp_r, ref_r)
        if dtype == torch.float32:
            assert max_abs < 1e-5, f"rank={r} max_abs={max_abs}"
            assert cos > 0.999999, f"rank={r} cos={cos}"
        else:
            assert max_abs <= 1e-2, f"rank={r} max_abs={max_abs}"
            assert cos > 0.9999, f"rank={r} cos={cos}"


def test_shard_block_tables_for_rank_striding():
    block_tables = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int32)
    seq_lens = torch.tensor([70], dtype=torch.int32)
    t0, l0 = shard_block_tables_for_rank(block_tables, seq_lens, 16, 2, 0)
    t1, l1 = shard_block_tables_for_rank(block_tables, seq_lens, 16, 2, 1)
    assert t0.tolist() == [[10, 12, 14]]
    assert t1.tolist() == [[11, 13]]
    assert l0.tolist() == [38]
    assert l1.tolist() == [32]


def test_env_knobs_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("TPU_CP_GLOBAL_KV_DECODE", raising=False)
    monkeypatch.delenv("TPU_CP_GLOBAL_KV_MIN_SEQ_LEN", raising=False)
    assert envs.TPU_CP_GLOBAL_KV_DECODE is False
    assert envs.TPU_CP_GLOBAL_KV_MIN_SEQ_LEN == DEFAULT_CP_GLOBAL_KV_MIN_SEQ_LEN

    monkeypatch.setenv("TPU_CP_GLOBAL_KV_DECODE", "1")
    monkeypatch.setenv("TPU_CP_GLOBAL_KV_MIN_SEQ_LEN", "4096")
    assert envs.TPU_CP_GLOBAL_KV_DECODE is True
    assert envs.TPU_CP_GLOBAL_KV_MIN_SEQ_LEN == 4096


def test_online_softmax_merge_immune_to_f32_ulp_absorption():
    """Huge finite LSEs (|lse| >= 2**24) must normalize weights to 1/R, not 1.0."""
    outs = [torch.full((1, 1, 4), 5.0, dtype=torch.float32) for _ in range(4)]
    lses = [torch.full((1, 1), -3.0e38, dtype=torch.float32) for _ in range(4)]
    merged_out, merged_lse = online_softmax_merge_partials(outs, lses)
    assert torch.isfinite(merged_out).all()
    torch.testing.assert_close(merged_out, torch.full((1, 1, 4), 5.0))
    assert torch.isfinite(merged_lse).all()


def test_online_softmax_merge_handles_pos_inf_lse_without_nan():
    """A +inf LSE shard must dominate cleanly without producing inf/inf NaNs."""
    outs = [
        torch.full((1, 1, 4), 3.0, dtype=torch.float32),
        torch.full((1, 1, 4), 7.0, dtype=torch.float32),
        torch.full((1, 1, 4), 9.0, dtype=torch.float32),
        torch.full((1, 1, 4), 11.0, dtype=torch.float32),
    ]
    lses = [
        torch.full((1, 1), float("inf"), dtype=torch.float32),
        torch.full((1, 1), 1.0, dtype=torch.float32),
        torch.full((1, 1), -10.0, dtype=torch.float32),
        torch.full((1, 1), float("-inf"), dtype=torch.float32),
    ]
    merged_out, merged_lse = online_softmax_merge_partials(outs, lses)
    assert torch.isfinite(merged_out).all()
    torch.testing.assert_close(merged_out, torch.full((1, 1, 4), 3.0))
    assert torch.isposinf(merged_lse).all()


def test_online_softmax_merge_masks_subnormal_nonfinite_bf16_shards():
    """A shard with tiny subnormal weight and non-finite output must not leak NaN."""
    outs = [
        torch.full((1, 1, 4), 2.5, dtype=torch.bfloat16),
        torch.full((1, 1, 4), float("inf"), dtype=torch.bfloat16),
        torch.full((1, 1, 4), float("-inf"), dtype=torch.bfloat16),
        torch.full((1, 1, 4), float("nan"), dtype=torch.bfloat16),
    ]
    lses = [
        torch.full((1, 1), 0.0, dtype=torch.bfloat16),
        torch.full((1, 1), -95.0, dtype=torch.bfloat16),
        torch.full((1, 1), -95.0, dtype=torch.bfloat16),
        torch.full((1, 1), float("-inf"), dtype=torch.bfloat16),
    ]
    merged_out, merged_lse = online_softmax_merge_partials(outs, lses)
    assert torch.isfinite(merged_out).all()
    torch.testing.assert_close(merged_out, torch.full((1, 1, 4), 2.5))
    assert torch.isfinite(merged_lse).all()


def test_merge_attn_results_bf16_precision_and_overflow_safety():
    """merge_attn_results upcasts to float32 so bf16 LSE preserves ln(2) and
    large finite outputs / +inf LSEs do not overflow or produce NaN."""
    from vllm_torchtpu.layers.adapter.cp_attention import merge_attn_results

    out_a = torch.full((1, 1, 4), 2.0e38, dtype=torch.bfloat16)
    out_b = torch.full((1, 1, 4), 2.0e38, dtype=torch.bfloat16)
    lse_a = torch.full((1, 1), 256.0, dtype=torch.bfloat16)
    lse_b = torch.full((1, 1), 256.0, dtype=torch.bfloat16)
    out, lse = merge_attn_results(out_a, lse_a, out_b, lse_b)
    assert out.dtype == torch.bfloat16
    assert lse.dtype == torch.float32
    assert torch.isfinite(out).all()
    torch.testing.assert_close(
        lse, torch.full((1, 1), 256.0 + math.log(2.0), dtype=torch.float32)
    )

    out_inf, lse_inf = merge_attn_results(
        torch.full((1, 1, 4), 4.0, dtype=torch.float32),
        torch.full((1, 1), float("inf"), dtype=torch.float32),
        torch.full((1, 1, 4), 8.0, dtype=torch.float32),
        torch.full((1, 1), 1.0, dtype=torch.float32),
    )
    assert torch.isfinite(out_inf).all()
    torch.testing.assert_close(out_inf, torch.full((1, 1, 4), 4.0))
    assert torch.isposinf(lse_inf).all()
