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
"""ERNIE 5.5 HCA attention: DeepSeek-V4's heavily compressed attention plus
ERNIE's output gate and VHA head mixing.

Per layer (vLLM-ERNIE ``Ernie5_5HCAAttentionMixin``)::

    qr, kv = q_norm(wq_a x), kv_norm(wkv x)
    o      = DSV4 HCA core(qr, kv)            # [T, H, 512], RoPE'd values
    o      = VHA(o)                           # head mix, commutes with inverse RoPE
    z      = wo_a(inverse_rope(o))            # per-group low rank; fused unless
                                              # wo_a keeps checkpoint blocks
    out    = wo_b(z * sigmoid(o_gate(qr)))
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import ColumnParallelLinear

from vllm_torchtpu.layers.adapter.linear_common import quantized_matmul
from vllm_torchtpu.models.vllm.deepseek_v4.attention import VllmDeepseekV4MLAAttention


class VHAPostMix(nn.Module):
    """Head mixing ``o[h] <- o[h] + sum_g (V U^T)[h, g] o[g]`` (rank-16 VHA).

    Heads are TP-sharded, so the rank-``r`` projection ``U^T o`` is summed over
    TP ranks in fp32, as vLLM-ERNIE's TP path does.
    """

    def __init__(self, num_heads: int, rank: int) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size:
            raise ValueError(f"VHA: TP {tp_size} must divide {num_heads} heads")
        num_local_heads = num_heads // tp_size
        self.U = nn.Parameter(torch.empty(num_local_heads, rank), requires_grad=False)
        self.V = nn.Parameter(torch.empty(num_local_heads, rank), requires_grad=False)
        for param in (self.U, self.V):
            param.weight_loader = self._load_local_heads  # type: ignore[attr-defined]

    @staticmethod
    def _load_local_heads(param: nn.Parameter, loaded: torch.Tensor) -> None:
        rows = param.shape[0]
        start = get_tensor_model_parallel_rank() * rows
        param.data.copy_(loaded[start : start + rows])

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        """``o``: [T, local heads, D]."""
        z = torch.einsum("hr,thd->trd", self.U.float(), o.float())
        z = tensor_model_parallel_all_reduce(z)
        mixed = o.float() + torch.einsum("hr,trd->thd", self.V.float(), z)
        return mixed.to(o.dtype)


class Ernie55HCAAttention(VllmDeepseekV4MLAAttention):
    """DeepSeek-V4 HCA (compressed KV + sliding window + sink) with ERNIE's
    sigmoid output gate on ``wo_b``'s input and VHA before ``wo_a``."""

    def __init__(self, vllm_config: VllmConfig, prefix: str, vha_rank: int) -> None:
        super().__init__(vllm_config, prefix=prefix)
        if self.indexer is not None:
            raise NotImplementedError(
                f"{prefix}: ERNIE 5.5 HCA layers have no indexer "
                f"(compress ratio {self.compress_ratio})"
            )
        # Split by o-group like wo_a, so each rank gates its own groups.
        self.o_gate = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=vllm_config.quant_config,
            return_bias=False,
            prefix=f"{prefix}.o_gate",
        )
        self.vha = VHAPostMix(self.n_heads, vha_rank)

    @property
    def _wo_a_blockwise(self) -> bool:
        """Whether wo_a kept its checkpoint blocks (a blockwise scale), which
        DeepSeek-V4's fused inverse-RoPE o-projection (per-channel) cannot
        take."""
        return cast(torch.Tensor, self.wo_a.weight_scale).ndim == 4

    @property
    def o_proj_op(self):
        """DeepSeek-V4's fused op for a per-channel wo_a, else None."""
        if self._wo_a_blockwise:
            return None
        return VllmDeepseekV4MLAAttention.o_proj_op.fget(self)

    def _inverse_rope(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Undo the interleaved RoPE on each head's trailing channels."""
        cos_sin = self.rotary_emb.cos_sin_cache[positions].float()
        cos, sin = (t[:, None, :] for t in cos_sin.chunk(2, dim=-1))
        rope_dim = cos_sin.shape[-1]
        nope, pe = o.split([o.shape[-1] - rope_dim, rope_dim], dim=-1)
        pe = pe.float().unflatten(-1, (rope_dim // 2, 2))
        even, odd = pe[..., 0], pe[..., 1]
        pe = torch.stack([even * cos + odd * sin, odd * cos - even * sin], dim=-1)
        return torch.cat([nope, pe.flatten(-2).to(o.dtype)], dim=-1)

    def _blockwise_wo_a(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """``wo_a(inverse_rope(o))`` per o-group on the blockwise matmul."""
        groups = self._inverse_rope(o, positions).unflatten(
            1, (self.n_local_groups, -1)
        )
        weight = cast(torch.Tensor, self.wo_a.weight)
        scale = cast(torch.Tensor, self.wo_a.weight_scale)
        rank = self.o_lora_rank
        return torch.cat(
            [
                quantized_matmul(
                    groups[:, g].flatten(1),
                    weight[:, g * rank : (g + 1) * rank].contiguous(),
                    scale[..., g * rank : (g + 1) * rank].contiguous(),
                )
                for g in range(self.n_local_groups)
            ],
            dim=-1,
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        # Here rather than in load_weights so dummy-weight loads get it too.
        self.compressor.transpose_wkv_wgate()

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if positions.ndim > 1:
            positions = positions.flatten()
        qr_kv, _ = self.attn_gemm(hidden_states)
        qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)
        qr = self.q_norm(qr)
        kv = self.kv_norm(kv)
        o = self.attention_impl(hidden_states, qr, kv, None, positions, None)
        gate = torch.sigmoid(cast(torch.Tensor, self.o_gate(qr)))
        o = self.vha(o)
        if self._wo_a_blockwise:
            z = self._blockwise_wo_a(o, positions)
        else:
            z = self.o_proj_op(
                o,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.wo_a.weight,
                self.wo_a.weight_scale,
            )
        out = self.wo_b(z * gate)
        if isinstance(out, tuple):
            out = out[0]
        return out
