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
"""Context-Parallel Global KV-Head Decode (CP-KV) for replicated KV heads.

When a global attention layer has fewer KV heads than tensor-parallel ranks
(``0 < total_num_kv_heads < tp_size`` and ``tp_size % total_num_kv_heads == 0``),
standard TP duplicates each KV head across ``R = tp_size // total_num_kv_heads``
ranks (e.g., Gemma 4 31B Dense with 4 global KV heads on TP=8 has ``R = 2``;
Gemma 4 26B MoE with 2 global KV heads on TP=8 has ``R = 4``).

Instead of reading identical KV blocks on all ``R`` ranks, CP-KV shards KV
blocks page-interleaved across each ``R``-rank KV-head replica subgroup
(``page_idx % R == cp_rank``), gathers queries across the subgroup, runs local
attention returning ``(output, lse)``, and merges via exact online-softmax
LSE reduction. Short-context regimes where collective latency outweighs KV
HBM bandwidth savings remain on the replicated fast path via ``min_seq_len``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

# Calibrated from TPU v6e-8 ablations across R in {2, 4}, B in [1..64], and
# BF16/FP8 KV dtypes; updated to keep short contexts on the replicated path.
DEFAULT_CP_GLOBAL_KV_MIN_SEQ_LEN = 2048


@dataclass(frozen=True)
class CPGlobalKVConfig:
    """Configuration gating Context-Parallel Global KV-Head Decode."""

    enabled: bool = False
    min_seq_len: int = DEFAULT_CP_GLOBAL_KV_MIN_SEQ_LEN


def compute_kv_replica_factor(total_num_kv_heads: int, tp_size: int) -> int:
    """Return KV-head replication factor ``R = tp_size // total_num_kv_heads``.

    Returns 1 when KV heads are not replicated across TP ranks (i.e.,
    ``total_num_kv_heads >= tp_size``) or when ``tp_size`` is not evenly
    divisible by ``total_num_kv_heads``.
    """
    if (
        tp_size <= 1
        or total_num_kv_heads <= 0
        or total_num_kv_heads >= tp_size
        or tp_size % total_num_kv_heads != 0
    ):
        return 1
    return tp_size // total_num_kv_heads


def resolve_cp_global_kv_size(
    total_num_kv_heads: int,
    tp_size: int,
    *,
    sliding_window: int | None,
    max_seq_len: int | None,
    config: CPGlobalKVConfig,
) -> int:
    """Return effective CP-KV subgroup size ``R >= 2``, or 1 if disabled.

    Sliding-window layers stay on the replicated path because their effective
    KV length is bounded by the window size. Global layers whose configured
    ``max_seq_len`` falls below ``config.min_seq_len`` also stay replicated so
    collective latency does not regress short-context decode.
    """
    if not config.enabled:
        return 1
    if sliding_window is not None:
        return 1
    if max_seq_len is not None and max_seq_len < config.min_seq_len:
        return 1
    return compute_kv_replica_factor(total_num_kv_heads, tp_size)


def kv_replica_group_ranks(
    tp_rank: int, tp_size: int, replica_factor: int
) -> tuple[int, tuple[int, ...]]:
    """Return ``(cp_rank, group_ranks)`` for a rank's KV-head replica group."""
    if replica_factor <= 0 or tp_size % replica_factor != 0:
        raise ValueError(
            f"replica_factor={replica_factor} must divide tp_size={tp_size}."
        )
    if not (0 <= tp_rank < tp_size):
        raise ValueError(f"tp_rank={tp_rank} out of range [0, {tp_size}).")
    lane, cp_rank = divmod(tp_rank, replica_factor)
    start = lane * replica_factor
    return cp_rank, tuple(range(start, start + replica_factor))


def cp_local_kv_len(seq_len: int, block_size: int, cp_size: int, cp_rank: int) -> int:
    """Number of tokens owned by ``cp_rank`` under page-interleaved sharding.

    Page ``p`` (covering tokens ``[p * block_size, (p + 1) * block_size)``) is
    owned by ``p % cp_size``, matching ``batched_rpa.schedule_cp``.
    """
    if seq_len <= 0:
        return 0
    super_page = cp_size * block_size
    full_super, rem = divmod(seq_len, super_page)
    rank_rem = max(0, min(block_size, rem - cp_rank * block_size))
    return full_super * block_size + rank_rem


def shard_block_tables_for_rank(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    cp_size: int,
    cp_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice global ``block_tables`` and ``seq_lens`` for one CP-KV rank.

    Args:
        block_tables: ``[B, max_num_blocks]`` global physical block indices.
        seq_lens: ``[B]`` global sequence lengths.
        block_size: tokens per physical block.
        cp_size: number of ranks sharing this KV head (``R``).
        cp_rank: rank index in ``[0, cp_size)``.

    Returns:
        ``(local_block_tables, local_seq_lens)`` for ``cp_rank``.
    """
    local_tables = block_tables[:, cp_rank::cp_size].contiguous()
    local_lens = torch.tensor(
        [
            cp_local_kv_len(int(s), block_size, cp_size, cp_rank)
            for s in seq_lens.tolist()
        ],
        dtype=seq_lens.dtype,
        device=seq_lens.device,
    )
    return local_tables, local_lens


def online_softmax_merge_partials(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax merge of ``R`` partial ``(output, lse)`` pairs.

    Computes normalized weights directly in ``float32`` via
    ``w_r = exp(lse_r - m) / sum_j exp(lse_j - m)`` so large finite LSEs
    (``|lse| >= 2**24``) are immune to ``float32`` ULP absorption in
    ``lse - logsumexp(lses)``. Safely handles empty shards (``lse == -inf``),
    ``+inf`` LSEs (splitting weight equally among ``+inf`` shards without
    ``inf / inf`` NaNs), and non-finite partial outputs on masked/subnormal
    shards.

    Args:
        outputs: sequence of ``R`` tensors of shape ``[B, H, D]``.
        lses: sequence of ``R`` tensors of shape ``[B, H]`` (natural-log LSE).

    Returns:
        ``(merged_output [B, H, D], merged_lse [B, H])`` in ``float32``.
    """
    if not outputs or len(outputs) != len(lses):
        raise ValueError("outputs and lses must be non-empty and equal length.")
    stacked_lse = torch.stack([lse.to(torch.float32) for lse in lses], dim=0)
    max_lse = stacked_lse.amax(dim=0)
    pos_inf_mask = torch.isposinf(stacked_lse)
    any_pos_inf = pos_inf_mask.any(dim=0)
    finite_max = torch.isfinite(max_lse)
    safe_max = torch.where(finite_max, max_lse, torch.zeros_like(max_lse))

    finite_weights = torch.where(
        finite_max.unsqueeze(0),
        torch.exp(stacked_lse - safe_max.unsqueeze(0)),
        torch.zeros_like(stacked_lse),
    )
    raw_weights = torch.where(
        any_pos_inf.unsqueeze(0),
        pos_inf_mask.to(torch.float32),
        finite_weights,
    )
    denom = raw_weights.sum(dim=0)
    safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
    norm_weights = raw_weights / safe_denom.unsqueeze(0)
    merged_lse = torch.where(finite_max, max_lse + torch.log(safe_denom), max_lse)

    acc = torch.zeros_like(outputs[0], dtype=torch.float32)
    for idx, out in enumerate(outputs):
        out_f32 = out.to(torch.float32)
        weight = norm_weights[idx].unsqueeze(-1)
        safe_out = torch.where(
            torch.isfinite(out_f32), out_f32, torch.zeros_like(out_f32)
        )
        acc = acc + torch.where(weight > 0, safe_out * weight, torch.zeros_like(acc))
    return acc, merged_lse


def local_paged_decode_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    local_block_tables: torch.Tensor,
    local_seq_lens: torch.Tensor,
    scale: float,
    kv_head_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local paged decode attention over one rank's KV shard.

    Args:
        query: ``[B, H, D]`` queries (all Q heads belonging to this KV head).
        k_cache: ``[num_blocks, block_size, num_kv_heads, D]``.
        v_cache: ``[num_blocks, block_size, num_kv_heads, D]``.
        local_block_tables: ``[B, max_local_blocks]`` physical block IDs.
        local_seq_lens: ``[B]`` number of valid tokens on this rank per seq.
        scale: attention logit scale (typically ``head_dim ** -0.5``).
        kv_head_idx: local KV head index (default 0 for replicated KV heads).

    Returns:
        ``(output [B, H, D], lse [B, H])`` in ``float32``. Sequences with
        ``local_seq_len == 0`` return zero output and ``-inf`` LSE.
    """
    batch_size, num_heads, head_dim = query.shape
    block_size = k_cache.shape[1]
    out = torch.zeros(
        (batch_size, num_heads, head_dim),
        dtype=torch.float32,
        device=query.device,
    )
    lse = torch.full(
        (batch_size, num_heads),
        float("-inf"),
        dtype=torch.float32,
        device=query.device,
    )
    for b in range(batch_size):
        s_len = int(local_seq_lens[b].item())
        if s_len <= 0:
            continue
        num_blocks = (s_len + block_size - 1) // block_size
        blk_ids = local_block_tables[b, :num_blocks].to(torch.long)
        k_seq = k_cache[blk_ids, :, kv_head_idx, :].reshape(-1, head_dim)[:s_len]
        v_seq = v_cache[blk_ids, :, kv_head_idx, :].reshape(-1, head_dim)[:s_len]
        q_b = query[b].to(torch.float32)
        scores = torch.matmul(q_b, k_seq.to(torch.float32).transpose(0, 1)) * scale
        lse_b = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse_b.unsqueeze(-1))
        out[b] = torch.matmul(probs, v_seq.to(torch.float32))
        lse[b] = lse_b
    return out, lse


def cp_global_kv_decode_step(
    query_shards: Sequence[torch.Tensor],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    kv_head_idx: int = 0,
) -> list[torch.Tensor]:
    """Simulate a full ``R``-rank CP-KV paged decode step across a replica group.

    Args:
        query_shards: ``R`` tensors each of shape ``[B, H_local, D]``.
        k_cache: ``[num_blocks, block_size, num_kv_heads, D]``.
        v_cache: ``[num_blocks, block_size, num_kv_heads, D]``.
        block_tables: ``[B, max_num_blocks]`` global block table.
        seq_lens: ``[B]`` global sequence lengths.
        scale: attention logit scale.
        kv_head_idx: KV head index in cache.

    Returns:
        List of ``R`` tensors each of shape ``[B, H_local, D]`` matching
        ``query_shards[r].dtype``.
    """
    cp_size = len(query_shards)
    if cp_size <= 0:
        raise ValueError("query_shards must be non-empty.")
    block_size = k_cache.shape[1]
    out_dtype = query_shards[0].dtype
    h_local = query_shards[0].shape[1]

    q_gathered = torch.cat(list(query_shards), dim=1)
    partial_outs: list[torch.Tensor] = []
    partial_lses: list[torch.Tensor] = []
    for r in range(cp_size):
        local_tables, local_lens = shard_block_tables_for_rank(
            block_tables, seq_lens, block_size, cp_size, r
        )
        o_r, lse_r = local_paged_decode_attention(
            q_gathered,
            k_cache,
            v_cache,
            local_tables,
            local_lens,
            scale=scale,
            kv_head_idx=kv_head_idx,
        )
        partial_outs.append(o_r)
        partial_lses.append(lse_r)

    merged_out, _ = online_softmax_merge_partials(partial_outs, partial_lses)
    merged_out = merged_out.to(out_dtype)
    return [
        merged_out[:, r * h_local : (r + 1) * h_local, :].contiguous()
        for r in range(cp_size)
    ]
