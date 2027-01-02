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
"""Temporary dummy for DeepSeek-V4.1 attention, for DSpark review only.

Replaced by the real ``deepseek_v41/attention.py`` (``DeepseekV41Attention``
with SWA/MLA, RoPE and the context-KV write path) when this PR is rebased onto
it; do not import it from anything else.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
from vllm.config import VllmConfig

from .cache import DsV41CacheMixin


class _StubSWACache(DsV41CacheMixin):
    """Minimal SWA cache placeholder exposing metadata prefix and cache state."""

    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix: str = prefix
        self.kv_cache = torch.empty(0)


class DeepseekV41Attention(nn.Module):
    """Temporary dummy attention exposing the interface DSpark imports.

    ``forward`` and ``project_context_kv`` are plain dense projections that only
    preserve the real input/output shapes (``[T, D] -> [T, D]`` and
    ``[T, D] -> [T, head_dim]``) and ``rotate`` is the identity, so DSpark can
    run end to end on CPU and TPU. No SWA/MLA math, RoPE, or KV-cache access
    happens here; those belong to the real DeepSeek-V4.1 attention PR.
    The projections are random-init (no checkpoint key loads them), so outputs
    are placeholders, not fail-fast errors: this stub must never be registered
    or served.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        topk_indices_buffer: Tensor | None = None,
        aux_stream_list: object = None,
        candidate_block_buffer: Tensor | None = None,
    ) -> None:
        super().__init__()
        del topk_indices_buffer, aux_stream_list, candidate_block_buffer
        hf_config = vllm_config.model_config.hf_config
        self.prefix: str = prefix
        self.window_size: int = int(hf_config.sliding_window)
        self.non_causal_multi_token_decode: bool = False
        self.dspark_block_size: int = 0
        self.swa_cache_layer = _StubSWACache(f"{prefix}.swa")
        local_heads = max(
            1,
            int(hf_config.num_attention_heads)
            // max(1, vllm_config.parallel_config.tensor_parallel_size),
        )
        self.attn_sink = nn.Parameter(
            torch.full((local_heads,), -float("inf"), dtype=torch.float32),
            requires_grad=False,
        )
        hidden_size = int(hf_config.hidden_size)
        kv_dim = int(getattr(hf_config, "head_dim", hidden_size))
        # Dummy-only parameter names that never collide with checkpoint keys.
        self.dummy_o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dummy_context_kv_proj = nn.Linear(hidden_size, kv_dim, bias=False)

    def project_context_kv(self, hidden_states: Tensor) -> Tensor:
        """Project ``[T, D]`` target hidden states to a ``[T, head_dim]`` KV latent.

        Contract for the real attention: return the post-``kv_norm``, pre-RoPE
        latent (``kv_norm(wkv(hidden_states))``, as upstream DSpark's
        ``precompute_and_store_context_kv`` does); ``rotate`` applies RoPE.
        """
        weight = self.dummy_context_kv_proj.weight
        return self.dummy_context_kv_proj(hidden_states.to(weight.dtype))

    def rotate(self, inputs: Tensor, positions: Tensor) -> Tensor:
        """Identity placeholder for RoPE on the context KV latent."""
        del positions
        return inputs

    def forward(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        kv_cache: object = None,
    ) -> Tensor:
        """Map ``[T, D]`` attention input to ``[T, D]`` with one dense projection."""
        del positions, kv_cache
        weight = self.dummy_o_proj.weight
        return self.dummy_o_proj(hidden_states.to(weight.dtype))


__all__ = [
    "DeepseekV41Attention",
]
