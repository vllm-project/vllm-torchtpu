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
"""QSA (query-selected sparse attention) core module for Qwen4Exp.

Owns the checkpoint indexer weights (``index_qk_proj``, ``q_layernorm``,
``k_layernorm``) and holds the compact indexer cache the runner binds
(``index_pool``, ``raw_ring``). Two cores sit behind ``adapter/qsa.py``: the
plain-XLA kernel in ``kernels/qsa.py`` (fallback) and tokamax's fused
``qsa_attention`` (``forward_tokamax``), which runs from either the runner-bound
side caches or an explicit ``metadata.QsaCompactCache`` override. Attached as
``self.indexer`` on ``Qwen4ExpAttention`` so checkpoint paths
``self_attn.indexer.*`` match HF.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.models.qwen4_exp.adapter.qsa import (
    TokamaxQsaStatics,
    load_tokamax_qsa_op,
    qsa_attention,
    tokamax_qsa_attention,
)
from vllm_torchtpu.models.qwen4_exp.layers.attention.layout import (
    QKVLayout,
    TensorLayout,
    unfused_o,
    unfused_qkv,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers import Qwen4ExpTextConfig
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_torchtpu.models.qwen4_exp.adapter.qsa import TokamaxQsaOp
    from vllm_torchtpu.models.qwen4_exp.layers.attention.metadata import (
        QsaCompactCache,
        StepAttnMetadata,
    )


# tokamax QSA's default `prefill_group_size`; decode-only callers pass 1.
DEFAULT_PREFILL_GROUP_SIZE = 16

__all__ = [
    "DEFAULT_PREFILL_GROUP_SIZE",
    "Qwen4ExpQSA",
    "dense_max_model_len",
    "load_tokamax_qsa_op",
    "qsa_input_layouts",
    "qsa_output_layouts",
    "qsa_rope_params",
]


def qsa_rope_params(
    config: Qwen4ExpTextConfig, head_dim: int
) -> tuple[int, float] | None:
    """(rope_dim, rope_theta) when the model uses plain unscaled 1D RoPE.

    tokamax QSA rotates indexer vectors itself from token positions as
    ``theta ** (-2i / rope_dim)`` on the leading ``rope_dim`` channels, which
    matches the main rotary embedding only for the default RoPE type. Scaled
    variants and M-RoPE return None.
    """
    params = config.rope_parameters
    if not isinstance(params, dict):
        return None
    if params.get("rope_type", "default") != "default" or "mrope_section" in params:
        return None
    theta = params.get("rope_theta")
    factor = params.get("partial_rotary_factor", 1.0)
    rope_dim = params.get("rope_dim")
    if not isinstance(theta, (int, float)) or not isinstance(factor, (int, float)):
        return None
    if not isinstance(rope_dim, int):
        rope_dim = int(head_dim * factor)
    return rope_dim, float(theta)


def _check_prefill_group_size(group_size: int) -> None:
    if group_size < 1:
        raise ValueError(f"prefill_group_size must be >= 1, got {group_size}.")


def dense_max_model_len(config: Qwen4ExpTextConfig) -> int:
    """Longest sequence where every token fits in topk_blocks + open tail."""
    ratio = config.indexer_compress_ratio
    budget = config.indexer_budget
    assert ratio is not None and budget is not None
    topk_blocks = budget // ratio
    return (topk_blocks + 1) * ratio - 1


def qsa_input_layouts(
    dtype: torch.dtype, kv_layout: KVCacheLayout
) -> tuple[QKVLayout, ...]:
    """(q, kv) input layouts accepted by ``Qwen4ExpQSA.forward``."""
    if kv_layout is KVCacheLayout.LBHNC:
        return ()
    return (unfused_qkv(dtype),)


def qsa_output_layouts(
    dtype: torch.dtype, kv_layout: KVCacheLayout
) -> tuple[TensorLayout, ...]:
    """Attention output layouts produced by ``Qwen4ExpQSA.forward``."""
    if kv_layout is KVCacheLayout.LBHNC:
        return ()
    return (unfused_o(dtype),)


class Qwen4ExpQSA(nn.Module):
    """Sparse QSA core: indexer projections, indexer cache, and op dispatch.

    The indexer cache is two plain tensors (not parameters or buffers, so they
    stay out of ``state_dict()``) that the runner allocates and binds with
    ``bind_side_caches``:

    * ``index_pool``: compressed keys, ``bfloat16[num_index_pages,
      blocks_per_index_page // 2, 2, index_head_dim]``, with one index page
      per page of the main attention layer's KV pool.
    * ``raw_ring``: recent raw keys, ``bfloat16[num_ring_slots, ring_size,
      index_head_dim]``, one slot per request.
    """

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        *,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        scaling: float,
        qkv_layout: QKVLayout,
        main_attn_layer_name: str,
        quant_config: QuantizationConfig | None,
        prefix: str,
        tokamax_op: TokamaxQsaOp | None = None,
        default_prefill_group_size: int = DEFAULT_PREFILL_GROUP_SIZE,
    ) -> None:
        super().__init__()
        _check_prefill_group_size(default_prefill_group_size)
        if config.indexer_kv_heads != 1:
            raise NotImplementedError(
                f"QSA supports indexer_kv_heads=1, got {config.indexer_kv_heads}."
            )
        ratio = config.indexer_compress_ratio
        budget = config.indexer_budget
        index_head_dim = config.indexer_head_dim
        assert (
            config.indexer_n_heads is not None
            and index_head_dim is not None
            and ratio is not None
            and budget is not None
        )
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scaling = scaling
        self.qkv_layout = qkv_layout
        # The attention layer whose KV pool this layer indexes. The runner
        # sizes `index_pool` from that pool.
        self.main_attn_layer_name = main_attn_layer_name
        self.index_num_heads: int = config.indexer_n_heads
        self.index_head_dim: int = index_head_dim
        self.compress_ratio: int = ratio
        self.topk_blocks: int = budget // ratio
        self.norm_eps: float = config.rms_norm_eps
        # Self-attention prefix; keys this layer's compact caches.
        self.prefix = prefix
        rope = qsa_rope_params(config, head_dim) if tokamax_op is not None else None
        self.rope_dim: int = 0 if rope is None else rope[0]
        self.rope_theta: float = 0.0 if rope is None else rope[1]
        # Layer default for tokamax `prefill_group_size`; a step may override
        # it through `QsaCompactCache.prefill_group_size`.
        self.default_prefill_group_size = default_prefill_group_size
        # Resolved once by the caller so torch.compile never traces a cold
        # import; dropped when the layer's RoPE is not unscaled 1D RoPE.
        self.tokamax_op: TokamaxQsaOp | None = tokamax_op if rope is not None else None

        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_num_heads + 1) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer.index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        # Empty until the runner binds them; see `bind_side_caches`.
        self.index_pool = torch.empty(0, dtype=torch.bfloat16)
        self.raw_ring = torch.empty(0, dtype=torch.bfloat16)

    def bind_side_caches(
        self,
        *,
        index_pool: torch.Tensor | None = None,
        raw_ring: torch.Tensor | None = None,
    ) -> None:
        """Binds the runner-allocated indexer cache; ``None`` keeps a tensor."""
        if index_pool is not None:
            self.index_pool = self._checked_side_cache("index_pool", index_pool)
        if raw_ring is not None:
            self.raw_ring = self._checked_side_cache("raw_ring", raw_ring)

    def _checked_side_cache(self, name: str, cache: torch.Tensor) -> torch.Tensor:
        if cache.dtype != torch.bfloat16 or cache.shape[-1] != self.index_head_dim:
            raise ValueError(
                f"{name} must be bfloat16 [..., {self.index_head_dim}], got "
                f"{cache.dtype}{list(cache.shape)}."
            )
        return cache

    def _index_qk(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Indexer queries (q_layernorm applied, no RoPE) and raw keys."""
        qk, _ = self.index_qk_proj(hidden_states)
        index_q, raw_keys = qk.split(
            [self.index_num_heads * self.index_head_dim, self.index_head_dim], -1
        )
        index_q = self.q_layernorm(
            index_q.reshape(-1, self.index_num_heads, self.index_head_dim)
        )
        return index_q, raw_keys

    def index_norm_weight(self) -> torch.Tensor:
        """Multiplicative pooled-key norm weight: GemmaRMSNorm scales by 1 + w."""
        return 1.0 + self.k_layernorm.weight.float()

    def forward_tokamax(
        self,
        *,
        q: torch.Tensor,
        kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        hidden_states: torch.Tensor,
        main_pool: torch.Tensor,
        metadata: StepAttnMetadata,
        cache: QsaCompactCache,
        k_scale: float | None,
        v_scale: float | None,
        prefill_group_size: int | None = None,
    ) -> torch.Tensor:
        """Runs tokamax ``qsa_attention``: main KV write, indexer, attention.

        ``q``/``kv`` carry RoPE; the indexer inputs do not (tokamax rotates
        them). ``ring_size`` is read from ``cache.raw_ring`` by tokamax, so the
        same code serves rings sized for any number of speculative tokens.
        ``prefill_group_size`` overrides ``default_prefill_group_size`` for
        this call when given (e.g. 1 on decode-only steps).
        """
        group_size = (
            self.default_prefill_group_size
            if prefill_group_size is None
            else prefill_group_size
        )
        _check_prefill_group_size(group_size)
        op = self.tokamax_op
        if op is None or not isinstance(kv, tuple):
            raise NotImplementedError(
                "tokamax QSA needs the tokamax qsa_attention op and unfused "
                f"(k, v); layout is {self.qkv_layout}."
            )
        k, v = kv
        index_q, index_k = self._index_qk(hidden_states)
        return tokamax_qsa_attention(
            op,
            q=q.reshape(-1, self.num_heads, self.head_dim),
            k=k.reshape(-1, self.num_kv_heads, self.head_dim),
            v=v.reshape(-1, self.num_kv_heads, self.head_dim),
            index_q=index_q,
            index_k=index_k,
            main_pool=main_pool,
            index_pool=cache.index_pool,
            raw_ring=cache.raw_ring,
            seq_lens=metadata.seq_lens,
            query_start_loc=metadata.query_start_loc,
            block_tables=metadata.block_tables,
            distribution=metadata.request_distribution,
            index_norm_weight=self.index_norm_weight(),
            index_block_tables=cache.index_block_tables,
            raw_ring_indices=cache.raw_ring_indices,
            statics=TokamaxQsaStatics(
                compress_ratio=self.compress_ratio,
                topk_blocks=self.topk_blocks,
                rope_dim=self.rope_dim,
                rope_theta=self.rope_theta,
                scale=self.scaling,
                norm_eps=self.norm_eps,
                prefill_group_size=group_size,
            ),
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def forward(
        self,
        *,
        q: torch.Tensor,
        kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        main_pool: torch.Tensor,
        metadata: StepAttnMetadata | None,
        kv_scales: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
        dense_attn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Runs QSA core attention (KV update + indexer + sparse attend).

        Accepts ``(q, kv)`` in ``self.qkv_layout`` and returns ``o`` in
        ``qsa_output_layouts`` so switching QSA to packed layouts or Pallas KV
        writes stays confined to this module.
        """
        if not isinstance(kv, tuple):
            raise NotImplementedError(
                f"Qwen4ExpQSA does not yet accept packed KV layout {self.qkv_layout}."
            )
        k, v = kv
        q2d = q.reshape(-1, self.num_heads * self.head_dim)
        k2d = k.reshape(-1, self.num_kv_heads * self.head_dim)
        v2d = v.reshape(-1, self.num_kv_heads * self.head_dim)
        dense_out = dense_attn(q2d, k2d, v2d).view(-1, self.num_heads, self.head_dim)
        if main_pool.numel() == 0:
            return dense_out
        assert metadata is not None and kv_scales is not None
        assert self.index_pool.numel() > 0 and self.raw_ring.numel() > 0, (
            "Qwen4ExpQSA.bind_side_caches must bind index_pool and raw_ring "
            "before a forward with a bound main pool."
        )
        # A request's ring slot must outlive the step, so only the runner can
        # assign it; the op's row-index default would not survive reordering.
        assert metadata.qsa_raw_ring_indices is not None
        index_q, raw_keys = self._index_qk(hidden_states)
        # The op takes per-token rows, not the table: with `tpu_rope_in_graph`
        # the cache is an `InGraphCosSinCache`, which cannot cross `jax_op`.
        index_cos_sin = cos_sin_cache[positions]
        # A pooled key is rotated at the first position of its block.
        pooled_cos_sin = cos_sin_cache[
            (positions - (self.compress_ratio - 1)).clamp(min=0)
        ]
        return qsa_attention(
            q=q.reshape(-1, self.num_heads, self.head_dim),
            index_q=index_q,
            raw_keys=raw_keys,
            dense_out=dense_out,
            positions=positions,
            query_start_loc=metadata.query_start_loc,
            seq_lens=metadata.seq_lens,
            block_tables=metadata.block_tables,
            main_pool=main_pool,
            index_pool=self.index_pool,
            raw_ring=self.raw_ring,
            index_cos_sin=index_cos_sin,
            pooled_cos_sin=pooled_cos_sin,
            k_norm_weight=self.k_layernorm.weight,
            kv_scales=kv_scales,
            num_kv_heads=self.num_kv_heads,
            compress_ratio=self.compress_ratio,
            topk_blocks=self.topk_blocks,
            scale=self.scaling,
            norm_eps=self.norm_eps,
            raw_ring_indices=metadata.qsa_raw_ring_indices,
        )
