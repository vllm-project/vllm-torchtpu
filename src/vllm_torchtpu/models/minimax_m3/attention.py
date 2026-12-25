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
"""MiniMax-M3.1 MSA block-sparse attention sublayer on TPU."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from vllm.config import CacheConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MinimaxM3QKVParallelLinearWithIndexer,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope

from vllm_torchtpu.layers.adapter.attention import TPU_STR_DTYPE_TO_TORCH_DTYPE
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.minimax_m3.config import (
    SPARSE_BLOCK_SIZE_DEFAULT,
    sparse_cfg_get,
)
from vllm_torchtpu.models.minimax_m3.ops.msa import msa_paged_attention

_SUPPORTED_KV_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float8_e4m3fn,
)


def resolve_tpu_kv_dtype(cache_config: CacheConfig | None) -> torch.dtype | None:
    """Resolve KV cache dtype via `TPU_STR_DTYPE_TO_TORCH_DTYPE`.

    Supports `auto`, `bfloat16`, and E4M3 FP8 (`fp8` / `fp8_e4m3`);
    other formats such as `fp8_e5m2` are rejected because `index_k` packing
    and FP8 KV reads target `float8_e4m3fn`.
    """
    if cache_config is None:
        return None
    cache_dtype = str(cache_config.cache_dtype).lower().strip()
    if cache_dtype == "auto":
        return None
    dtype = TPU_STR_DTYPE_TO_TORCH_DTYPE.get(cache_dtype)
    if dtype not in _SUPPORTED_KV_DTYPES:
        raise ValueError(
            f"Unsupported KV cache dtype {cache_dtype!r} for MiniMax-M3.1 TPU "
            f"attention (resolved={dtype}; supported: auto, bfloat16, fp8, fp8_e4m3)."
        )
    return dtype


def _resolve_rope_parameters(config: Any, head_dim: int) -> dict[str, object]:
    """Resolve RoPE theta and partial rotary factor across nested & flat schemas."""
    raw = getattr(config, "rope_parameters", None)
    raw_dict = raw if isinstance(raw, dict) else {}
    theta = getattr(config, "rope_theta", None)
    if theta is None:
        theta = raw_dict.get("rope_theta", 10_000_000.0)
    factor = getattr(config, "partial_rotary_factor", None)
    if factor is None:
        factor = raw_dict.get("partial_rotary_factor")
    if factor is None:
        rotary_dim = getattr(config, "rotary_dim", None)
        factor = (float(rotary_dim) / head_dim) if rotary_dim is not None else 0.5
    resolved: dict[str, object] = dict(raw_dict)
    resolved["rope_theta"] = float(theta)
    resolved["partial_rotary_factor"] = float(factor)
    return resolved


def _tp_head_counts(config: Any) -> tuple[int, int, int]:
    """Return local (num_q_heads, num_kv_heads, num_index_q_heads) per TP rank."""
    tp = get_tensor_model_parallel_world_size()
    total_q = int(config.num_attention_heads)
    total_kv = int(config.num_key_value_heads)
    total_iq = int(sparse_cfg_get(config, "sparse_num_index_heads", total_kv))
    assert total_q % tp == 0
    assert (total_kv % tp == 0) if total_kv >= tp else (tp % total_kv == 0)
    assert (total_iq % tp == 0) if total_iq >= tp else (tp % total_iq == 0)
    return total_q // tp, max(1, total_kv // tp), max(1, total_iq // tp)


class MiniMaxM3SparseAttention(nn.Module):
    """MiniMax-M3.1 GQA + MSA block-max indexer + sparse paged attention."""

    def __init__(
        self,
        config: Any,
        *,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.head_dim = int(
            getattr(config, "head_dim", self.hidden_size // config.num_attention_heads)
        )
        self.idx_head_dim = int(
            sparse_cfg_get(config, "sparse_index_dim", self.head_dim)
        )
        if self.idx_head_dim != self.head_dim:
            raise NotImplementedError(
                f"MiniMax-M3.1 TPU attention requires index_head_dim == head_dim "
                f"(got {self.idx_head_dim} vs {self.head_dim})."
            )
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        self.total_idx_heads = int(
            sparse_cfg_get(config, "sparse_num_index_heads", self.total_num_kv_heads)
        )
        if self.total_idx_heads != self.total_num_kv_heads:
            raise NotImplementedError(
                f"MiniMax-M3.1 TPU attention requires sparse_num_index_heads == "
                f"num_key_value_heads (got {self.total_idx_heads} vs "
                f"{self.total_num_kv_heads})."
            )
        self.num_heads, self.num_kv_heads, self.num_index_q_heads = _tp_head_counts(
            config
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.iq_size = self.num_index_q_heads * self.idx_head_dim
        self.ik_size = self.idx_head_dim  # 1 shared index_k head replicated across TP
        self.scaling = self.head_dim**-0.5

        self.block_size = int(
            sparse_cfg_get(config, "sparse_block_size", SPARSE_BLOCK_SIZE_DEFAULT)
        )
        self.topk_blocks = int(sparse_cfg_get(config, "sparse_topk_blocks", 16))
        self.local_blocks = int(sparse_cfg_get(config, "sparse_local_block", 1))
        self.init_blocks = int(sparse_cfg_get(config, "sparse_init_block", 0))
        self.rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        # Validate configured KV dtype eagerly (rejects unsupported formats).
        resolve_tpu_kv_dtype(cache_config)

        # Fused Q/K/V + index_q/index_k projection matching upstream vllm@v0.34.0.
        self.qkv_proj = MinimaxM3QKVParallelLinearWithIndexer(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            self.total_idx_heads,
            self.idx_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            int(config.num_attention_heads) * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.q_norm = GemmaRMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.index_q_norm = GemmaRMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.index_k_norm = GemmaRMSNorm(self.head_dim, eps=self.rms_norm_eps)

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=int(getattr(config, "max_position_embeddings", 1048576)),
            rope_parameters=_resolve_rope_parameters(config, self.head_dim),
        )

        # Register main KV and index KV pools in the same cache group & block table.
        # Neither module's dense `forward()` is called: `msa_paged_attention` writes
        # both pools directly in place via donated JAX buffers and executes exact
        # causal attention for all sequence lengths (dense when <= topk_blocks,
        # top-k block-sparse otherwise).
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        # TODO(https://github.com/vllm-project/vllm-torchtpu/issues/2765): move
        # index KV to a key-only cache spec once supported to drop zero V slots.
        self.index_cache = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.index_cache",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv_idx, _ = self.qkv_proj(hidden_states)
        q, k, v, index_q, index_k = qkv_idx.split(
            [self.q_size, self.kv_size, self.kv_size, self.iq_size, self.ik_size],
            dim=-1,
        )

        # Per-head GemmaRMSNorm
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).reshape(
            -1, self.q_size
        )
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).reshape(
            -1, self.kv_size
        )
        index_q = self.index_q_norm(
            index_q.view(-1, self.num_index_q_heads, self.head_dim)
        ).reshape(-1, self.iq_size)
        index_k = self.index_k_norm(index_k.view(-1, 1, self.head_dim)).reshape(
            -1, self.ik_size
        )

        # Partial NeoX RoPE (rotary_dim=64) on both main and index branches
        q, k = self.rotary_emb(positions, q, k)
        index_q, index_k = self.rotary_emb(positions, index_q, index_k)

        main_pool = self.attn.kv_cache
        if main_pool.numel() > 0:
            assert main_pool.dtype.is_floating_point, (
                f"Main KV cache must be floating-point, got {main_pool.dtype}"
            )
            assert self.index_cache.kv_cache.dtype.is_floating_point, (
                f"Index KV cache must be floating-point, got "
                f"{self.index_cache.kv_cache.dtype}"
            )
            attn_metadata = get_forward_context().attn_metadata
            raw_metadata = (
                attn_metadata[self.attn.layer_name]
                if isinstance(attn_metadata, dict)
                else attn_metadata
            )
            assert raw_metadata is not None and not isinstance(raw_metadata, list)
            metadata = cast(AttentionMetadata, raw_metadata)
            kv_scales = torch.stack(
                [
                    cast(torch.Tensor, self.attn._k_scale),
                    cast(torch.Tensor, self.attn._v_scale),
                ]
            ).float()
            attn_out = msa_paged_attention(
                q=q.view(-1, self.num_heads, self.head_dim),
                k=k.view(-1, self.num_kv_heads, self.head_dim),
                v=v.view(-1, self.num_kv_heads, self.head_dim),
                index_q=index_q.view(-1, self.num_index_q_heads, self.head_dim),
                index_k=index_k.view(-1, self.head_dim),
                positions=positions,
                query_start_loc=cast(torch.Tensor, metadata.query_start_loc),
                seq_lens=cast(torch.Tensor, metadata.seq_lens),
                block_tables=cast(torch.Tensor, metadata.block_tables),
                main_pool=main_pool,
                index_pool=self.index_cache.kv_cache,
                kv_scales=kv_scales,
                num_kv_heads=self.num_kv_heads,
                block_size=self.block_size,
                topk_blocks=self.topk_blocks,
                local_blocks=self.local_blocks,
                init_blocks=self.init_blocks,
                scale=self.scaling,
            )
        else:
            attn_out = torch.zeros(
                (q.shape[0], self.num_heads, self.head_dim),
                dtype=q.dtype,
                device=q.device,
            )

        out, _ = self.o_proj(attn_out.reshape(-1, self.q_size))
        return out
