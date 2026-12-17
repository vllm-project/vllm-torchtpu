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
``k_layernorm``) and the indexer cache: ``index_pool``, a KV cache of its own
(``QsaIndexCache``), and ``raw_ring``, which the runner binds. All RoPE and
sparse compute live in ``kernels/qsa.py`` behind ``adapter/qsa.py``. Attached
as ``self.indexer`` on ``Qwen4ExpAttention`` so checkpoint paths
``self_attn.indexer.*`` match HF.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.layers.adapter.owned_kv_cache import TpuOwnedKVCache
from vllm_torchtpu.models.qwen4_exp.adapter.qsa import qsa_attention
from vllm_torchtpu.models.qwen4_exp.layers.attention.layout import (
    QKVLayout,
    TensorLayout,
    unfused_o,
    unfused_qkv,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from transformers import Qwen4ExpTextConfig
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.v1.attention.backend import AttentionImplBase
    from vllm.v1.kv_cache_interface import KVCacheSpec

    from vllm_torchtpu.models.qwen4_exp.layers.attention.metadata import (
        StepAttnMetadata,
    )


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


# Compressed keys of an index page are stored in pairs: block ``b`` of a page
# is at ``[page, b // 2, b % 2]``.
_INDEX_POOL_PACKING = 2


class QsaIndexCacheBackend(AttentionBackend):
    """Describes the KV cache group of QSA index pools to the runner.

    The pools are read and written by their layers' QSA op, not by an
    attention kernel. An index block is one page whatever its size (the
    inherited ``MultipleOf(1)`` kernel block size), and its block tables never
    enter the RPA page-table SMEM.
    """

    uses_rpa_smem_page_table: ClassVar[bool] = False

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_INDEX"

    @staticmethod
    def get_impl_cls() -> type[AttentionImplBase]:
        raise NotImplementedError("A QSA index pool has no attention kernel.")

    @staticmethod
    def get_builder_cls() -> None:
        raise NotImplementedError("The TPU runner builds all attention metadata.")


class QsaIndexCache(TpuOwnedKVCache):
    """The index pool of one QSA layer, as a KV cache of its own.

    vLLM gives the pool its own KV cache group and block tables. An index
    block covers the tokens of one KV block and holds one compressed key per
    ``compress_ratio`` of them, so ``kv_cache`` is ``bfloat16[num_blocks,
    blocks_per_index_page // 2, 2, index_head_dim]`` with
    ``blocks_per_index_page == block_size // compress_ratio``.

    It has no weights, so it is a plain object rather than a module.
    """

    def __init__(
        self, *, prefix: str, index_head_dim: int, compress_ratio: int
    ) -> None:
        vllm_config = get_current_vllm_config()
        self.layer_name = prefix
        self.index_head_dim = index_head_dim
        self.compress_ratio = compress_ratio
        # The platform may still raise `block_size` after the model is built,
        # so it is read when the runner asks for the spec and the shape.
        self._cache_config = vllm_config.cache_config
        # Empty until the runner binds the allocated pool.
        self.kv_cache = torch.empty(0, dtype=torch.bfloat16)
        layers = vllm_config.compilation_config.static_forward_context
        if prefix in layers:
            raise ValueError(f"Duplicate layer name: {prefix}")
        layers[prefix] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return QsaIndexCacheBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        del vllm_config  # The spec and the shape read the same cache config.
        return MLAAttentionSpec(
            block_size=self._block_size(),
            num_kv_heads=1,
            head_size=self.index_head_dim,
            dtype=torch.bfloat16,
            tokens_per_state=self.compress_ratio,
        )

    def kv_cache_shape(self, num_blocks: int) -> tuple[int, int, int, int]:
        """``[num_blocks, blocks_per_index_page // 2, 2, index_head_dim]``."""
        tokens_per_pair = self.compress_ratio * _INDEX_POOL_PACKING
        return (
            num_blocks,
            self._block_size() // tokens_per_pair,
            _INDEX_POOL_PACKING,
            self.index_head_dim,
        )

    def _block_size(self) -> int:
        """Tokens of one index block: the KV block size, in whole key pairs."""
        block_size = self._cache_config.block_size
        tokens_per_pair = self.compress_ratio * _INDEX_POOL_PACKING
        if block_size % tokens_per_pair:
            raise ValueError(
                f"{self.layer_name}: the KV block size ({block_size}) must be a "
                f"multiple of {tokens_per_pair} tokens ({_INDEX_POOL_PACKING} "
                f"compressed keys of compress_ratio={self.compress_ratio})."
            )
        return block_size


class Qwen4ExpQSA(nn.Module):
    """Sparse QSA core: indexer projections, indexer cache, and op dispatch.

    The indexer cache has two parts, neither a parameter or a buffer (so both
    stay out of ``state_dict()``):

    * ``index_cache``: the compressed keys, a KV cache of its own
      (``QsaIndexCache``) that the QSA op addresses through its own block
      tables.
    * ``raw_ring``: recent raw keys, ``bfloat16[num_ring_slots, ring_size,
      index_head_dim]``, one slot per request. The runner allocates it and
      binds it with ``bind_side_caches``.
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
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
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
        self.index_num_heads: int = config.indexer_n_heads
        self.index_head_dim: int = index_head_dim
        self.compress_ratio: int = ratio
        self.topk_blocks: int = budget // ratio
        self.norm_eps: float = config.rms_norm_eps

        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_num_heads + 1) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer.index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = GemmaRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.index_cache = QsaIndexCache(
            prefix=f"{prefix}.index_cache",
            index_head_dim=self.index_head_dim,
            compress_ratio=self.compress_ratio,
        )
        # Empty until the runner binds it; see `bind_side_caches`.
        self.raw_ring = torch.empty(0, dtype=torch.bfloat16)

    def bind_side_caches(self, *, raw_ring: torch.Tensor) -> None:
        """Binds the runner-allocated raw-key ring."""
        if (
            raw_ring.dtype != torch.bfloat16
            or raw_ring.shape[-1] != self.index_head_dim
        ):
            raise ValueError(
                f"raw_ring must be bfloat16 [..., {self.index_head_dim}], got "
                f"{raw_ring.dtype}{list(raw_ring.shape)}."
            )
        self.raw_ring = raw_ring

    def forward(
        self,
        *,
        q: torch.Tensor,
        kv: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        main_pool: torch.Tensor,
        metadata: StepAttnMetadata | None,
        index_block_tables: torch.Tensor | None,
        kv_scales: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
        dense_attn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Runs QSA core attention (KV update + indexer + sparse attend).

        Accepts ``(q, kv)`` in ``self.qkv_layout`` and returns ``o`` in
        ``qsa_output_layouts`` so switching QSA to packed layouts or Pallas KV
        writes stays confined to this module. ``metadata`` is the step
        metadata of the main attention layer and ``index_block_tables`` the
        block tables of ``index_cache``; both are None before the KV caches
        exist.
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
        assert index_block_tables is not None
        index_pool = self.index_cache.kv_cache
        assert index_pool.numel() > 0 and self.raw_ring.numel() > 0, (
            "Qwen4ExpQSA needs its index pool and raw_ring bound before a "
            "forward with a bound main pool."
        )
        # A request's ring slot must outlive the step, so only the runner can
        # assign it; the op's row-index default would not survive reordering.
        assert metadata.qsa_raw_ring_indices is not None
        qk, _ = self.index_qk_proj(hidden_states)
        index_q, raw_keys = qk.split(
            [self.index_num_heads * self.index_head_dim, self.index_head_dim], -1
        )
        index_q = self.q_layernorm(
            index_q.reshape(-1, self.index_num_heads, self.index_head_dim)
        )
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
            index_pool=index_pool,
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
            index_block_tables=index_block_tables,
        )
