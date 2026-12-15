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
"""MiMo-V2 checkpoint layout helpers: plain torch, no vLLM or TPU imports."""

from __future__ import annotations

import torch

# Checkpoint tensors the text backbone does not serve: the omni encoders and
# the speech embeddings. The MTP drafter (`model.mtp.*`) is skipped by the
# upstream `MiMoV2Model.load_weights`.
NON_TEXT_PREFIXES: tuple[str, ...] = (
    "visual.",
    "audio_encoder.",
    "speech_embeddings.",
)


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def fused_qkv_rank_rows(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    ckpt_tp: int,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Row indices of `tp_rank`'s `[Q | K | V]` slice in a pre-sharded fused qkv_proj.

    The checkpoint stores the fused projection as `ckpt_tp` chunks
    `[Q_0 K_0 V_0 | Q_1 K_1 V_1 | ...]`, each holding `num_heads / ckpt_tp` Q
    heads and `num_kv_heads / ckpt_tp` K and V heads. A rank owns Q heads
    `[r * H/tp, (r+1) * H/tp)` and, like vLLM's `QKVParallelLinear`, KV head
    `r // (tp / KV)` when there are fewer KV heads than ranks.
    """
    if num_heads % ckpt_tp or num_kv_heads % ckpt_tp or num_heads % tp_size:
        raise ValueError(
            f"fused qkv_proj: {num_heads} q / {num_kv_heads} kv heads do not split "
            f"into {ckpt_tp} checkpoint chunks and {tp_size} ranks"
        )
    if tp_size <= num_kv_heads:
        if num_kv_heads % tp_size:
            raise ValueError(f"{num_kv_heads} kv heads do not split over tp={tp_size}")
        per_rank = num_kv_heads // tp_size
        kv_heads = range(tp_rank * per_rank, (tp_rank + 1) * per_rank)
    else:
        if tp_size % num_kv_heads:
            raise ValueError(f"tp={tp_size} does not replicate {num_kv_heads} kv heads")
        kv_heads = [tp_rank // (tp_size // num_kv_heads)]
    q_per_rank = num_heads // tp_size
    q_heads = range(tp_rank * q_per_rank, (tp_rank + 1) * q_per_rank)

    q_per_chunk = num_heads // ckpt_tp
    kv_per_chunk = num_kv_heads // ckpt_tp
    q_rows = q_per_chunk * head_dim
    k_rows = kv_per_chunk * head_dim
    chunk_rows = q_rows + k_rows + kv_per_chunk * v_head_dim

    def head_rows(chunk: int, offset: int, width: int) -> torch.Tensor:
        return chunk * chunk_rows + offset + torch.arange(width)

    rows = [
        head_rows(h // q_per_chunk, (h % q_per_chunk) * head_dim, head_dim)
        for h in q_heads
    ]
    rows += [
        head_rows(h // kv_per_chunk, q_rows + (h % kv_per_chunk) * head_dim, head_dim)
        for h in kv_heads
    ]
    rows += [
        head_rows(
            h // kv_per_chunk,
            q_rows + k_rows + (h % kv_per_chunk) * v_head_dim,
            v_head_dim,
        )
        for h in kv_heads
    ]
    return torch.cat(rows)


def dequantize_fused_qkv_rows(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    rows: torch.Tensor,
    *,
    ckpt_tp: int,
    block: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize `rows` of a block-fp8 fused qkv_proj.

    The block scales are tiled per checkpoint chunk (`ceil(chunk_rows / block)`
    scale rows each, so a chunk boundary may fall inside a block) or, when the
    chunks are whole blocks, form one continuous grid; both index the same way
    for whole-block chunks.
    """
    out_features, in_features = weight.shape
    chunk_rows = out_features // ckpt_tp
    chunk_scale_rows = _cdiv(chunk_rows, block)
    if weight_scale_inv.shape[0] == ckpt_tp * chunk_scale_rows:
        scale_rows = (rows // chunk_rows) * chunk_scale_rows + (
            rows % chunk_rows
        ) // block
    elif weight_scale_inv.shape[0] == _cdiv(out_features, block):
        scale_rows = rows // block
    else:
        raise ValueError(
            f"fused qkv_proj scale has {weight_scale_inv.shape[0]} rows; expected "
            f"{ckpt_tp * chunk_scale_rows} (per chunk) or {_cdiv(out_features, block)}"
        )
    if weight_scale_inv.shape[1] != _cdiv(in_features, block):
        raise ValueError(
            f"fused qkv_proj scale has {weight_scale_inv.shape[1]} columns for "
            f"{in_features} inputs at block {block}"
        )
    scales = weight_scale_inv.to(torch.float32)[scale_rows]
    scales = scales.repeat_interleave(block, dim=1)[:, :in_features]
    return (weight[rows].to(torch.float32) * scales).to(out_dtype)
