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
``k_layernorm``) and holds the indexer cache the runner binds (``index_pool``,
``raw_ring``). Two cores sit behind ``adapter/qsa.py``: the plain-XLA kernel
in ``kernels/qsa.py`` (``forward``, ``CoreAttn.QSA``) and tokamax's fused
``qsa_attention`` (``forward_tokamax``, opt-in ``CoreAttn.TOKAMAX_QSA``).
Attached as ``self.indexer`` on ``Qwen4ExpAttention`` so checkpoint paths
``self_attn.indexer.*`` match HF.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.models.qwen4_exp.adapter.qsa import (
    INDEX_POOL_PACKING,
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

    from vllm_torchtpu.models.qwen4_exp.layers.attention.metadata import (
        StepAttnMetadata,
    )

# tokamax QSA's static query group for prefill and verify rows; at most 32.
DEFAULT_PREFILL_GROUP_SIZE = 16
_MAX_PREFILL_GROUP_SIZE = 32


_SIDE_CACHE_DTYPE = torch.bfloat16
_INDEX_POOL_NDIM = 4
_RAW_RING_NDIM = 3
_MIN_MAIN_POOL_NDIM = 2


def qsa_ring_size(compress_ratio: int, num_speculative_tokens: int) -> int:
    """Raw keys a ring keeps per request.

    The smallest multiple of ``compress_ratio`` that holds an open block plus
    the speculative tokens of one step, so keys of rejected tokens never
    overwrite the open block's and are rewritten before they are read.
    """
    return round_up(compress_ratio + num_speculative_tokens, compress_ratio)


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
        rope_dim: int = 0,
        rope_theta: float = 0.0,
        prefill_group_size: int = DEFAULT_PREFILL_GROUP_SIZE,
        tokamax: bool = False,
    ) -> None:
        super().__init__()
        if not 1 <= prefill_group_size <= _MAX_PREFILL_GROUP_SIZE:
            raise ValueError(
                f"prefill_group_size must be in [1, {_MAX_PREFILL_GROUP_SIZE}], "
                f"got {prefill_group_size}."
            )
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
        # tokamax-only statics: main RoPE geometry (tokamax rotates indexer
        # vectors itself) and the static, never shape-derived query group.
        self.rope_dim = rope_dim
        self.rope_theta = rope_theta
        self.prefill_group_size = prefill_group_size
        if tokamax:
            # Register the tokamax custom op outside torch.compile tracing.
            load_tokamax_qsa_op()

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
        self.index_pool = torch.empty(0, dtype=_SIDE_CACHE_DTYPE)
        self.raw_ring = torch.empty(0, dtype=_SIDE_CACHE_DTYPE)

    @property
    def cache_hit_alignment_divisor(self) -> int:
        """Prefix-cache hits must end on a compressed-block boundary."""
        return self.compress_ratio

    def index_pool_spec(
        self, main_pool_shape: tuple[int, ...]
    ) -> tuple[tuple[int, int, int, int], torch.dtype]:
        """Shape and dtype of the index pool sharing block tables with `main_pool`."""
        tokens_per_pair = self.compress_ratio * INDEX_POOL_PACKING
        if len(main_pool_shape) < _MIN_MAIN_POOL_NDIM:
            raise ValueError(
                f"The QSA index pool of {self.main_attn_layer_name} needs a KV pool "
                f"[num_pages, page_size, ...], got {main_pool_shape}."
            )
        num_pages, page_size = main_pool_shape[:2]
        if num_pages <= 0 or page_size <= 0 or page_size % tokens_per_pair:
            raise ValueError(
                f"The QSA index pool of {self.main_attn_layer_name} needs a KV pool "
                "[num_pages, page_size, ...] whose page_size is a multiple of "
                f"{tokens_per_pair} tokens ({INDEX_POOL_PACKING} compressed keys of "
                f"compress_ratio={self.compress_ratio}), got {main_pool_shape}."
            )
        return (
            (
                num_pages,
                page_size // tokens_per_pair,
                INDEX_POOL_PACKING,
                self.index_head_dim,
            ),
            _SIDE_CACHE_DTYPE,
        )

    def index_bytes_per_block(self, block_size: int) -> int:
        """Index-pool bytes required for one scheduler block of `block_size` tokens."""
        tokens_per_pair = self.compress_ratio * INDEX_POOL_PACKING
        if block_size <= 0 or block_size % tokens_per_pair:
            raise ValueError(
                f"The QSA index pool of {self.main_attn_layer_name} needs a "
                f"block_size that is a positive multiple of {tokens_per_pair} "
                f"tokens ({INDEX_POOL_PACKING} compressed keys of "
                f"compress_ratio={self.compress_ratio}), got {block_size}."
            )
        return (
            (block_size // self.compress_ratio)
            * self.index_head_dim
            * _SIDE_CACHE_DTYPE.itemsize
        )

    def raw_ring_spec(
        self, num_slots: int, num_speculative_tokens: int
    ) -> tuple[tuple[int, int, int], torch.dtype]:
        """Shape and dtype of this layer's raw-key ring for `num_slots` requests."""
        if num_slots <= 0:
            raise ValueError(f"QSA raw_ring needs num_slots > 0, got {num_slots}.")
        return (
            (
                num_slots,
                qsa_ring_size(self.compress_ratio, num_speculative_tokens),
                self.index_head_dim,
            ),
            _SIDE_CACHE_DTYPE,
        )

    def bind_side_caches(
        self,
        *,
        index_pool: torch.Tensor | None = None,
        raw_ring: torch.Tensor | None = None,
    ) -> None:
        """Binds the runner-allocated indexer cache; ``None`` keeps a tensor."""
        if index_pool is not None and (
            index_pool.dtype != _SIDE_CACHE_DTYPE
            or index_pool.ndim != _INDEX_POOL_NDIM
            or index_pool.shape[0] <= 0
            or index_pool.shape[1] <= 0
            or index_pool.shape[2:] != (INDEX_POOL_PACKING, self.index_head_dim)
        ):
            raise ValueError(
                "index_pool must be a non-empty bfloat16 "
                f"[num_pages, blocks // {INDEX_POOL_PACKING}, "
                f"{INDEX_POOL_PACKING}, {self.index_head_dim}], got "
                f"{index_pool.dtype}{list(index_pool.shape)}."
            )
        if raw_ring is not None and (
            raw_ring.dtype != _SIDE_CACHE_DTYPE
            or raw_ring.ndim != _RAW_RING_NDIM
            or raw_ring.shape[0] <= 0
            or raw_ring.shape[1] <= 0
            or raw_ring.shape[1] % self.compress_ratio != 0
            or raw_ring.shape[2] != self.index_head_dim
        ):
            raise ValueError(
                "raw_ring must be bfloat16 [num_slots, ring_size, "
                f"{self.index_head_dim}] with ring_size a positive multiple "
                f"of compress_ratio={self.compress_ratio}, got "
                f"{raw_ring.dtype}{list(raw_ring.shape)}."
            )
        if index_pool is not None:
            self.index_pool = index_pool
        if raw_ring is not None:
            self.raw_ring = raw_ring

    def unbind_side_caches(
        self, *, index_pool: bool = False, raw_ring: bool = False
    ) -> None:
        """Resets the requested side-cache tensor(s) to their empty unbound state."""
        if index_pool:
            self.index_pool = torch.empty(0, dtype=_SIDE_CACHE_DTYPE)
        if raw_ring:
            self.raw_ring = torch.empty(0, dtype=_SIDE_CACHE_DTYPE)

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
        raw_ring_indices: torch.Tensor,
        k_scale: float | None,
        v_scale: float | None,
    ) -> torch.Tensor:
        """Runs tokamax ``qsa_attention``: main KV write, indexer, attention.

        Reads and updates the runner-bound ``index_pool`` and ``raw_ring``;
        ``index_pool`` shares the main block tables. ``q``/``kv`` carry RoPE;
        the indexer inputs do not (tokamax rotates them). tokamax reads
        ``ring_size`` from ``raw_ring``, so the same code serves rings sized
        for any number of speculative tokens.
        """
        if not isinstance(kv, tuple):
            raise NotImplementedError(
                f"tokamax QSA does not yet accept packed KV layout {self.qkv_layout}."
            )
        k, v = kv
        index_q, index_k = self._index_qk(hidden_states)
        return tokamax_qsa_attention(
            q=q.reshape(-1, self.num_heads, self.head_dim),
            k=k.reshape(-1, self.num_kv_heads, self.head_dim),
            v=v.reshape(-1, self.num_kv_heads, self.head_dim),
            index_q=index_q,
            index_k=index_k,
            main_pool=main_pool,
            index_pool=self.index_pool,
            raw_ring=self.raw_ring,
            seq_lens=metadata.seq_lens,
            query_start_loc=metadata.query_start_loc,
            block_tables=metadata.block_tables,
            distribution=metadata.request_distribution,
            index_norm_weight=self.index_norm_weight(),
            index_block_tables=None,
            raw_ring_indices=raw_ring_indices,
            compress_ratio=self.compress_ratio,
            topk_blocks=self.topk_blocks,
            rope_dim=self.rope_dim,
            rope_theta=self.rope_theta,
            scale=self.scaling,
            norm_eps=self.norm_eps,
            prefill_group_size=self.prefill_group_size,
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
