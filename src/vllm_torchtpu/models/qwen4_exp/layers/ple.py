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
"""Qwen4Exp per-layer embeddings (PLE): n-gram lookup + fused gate-conv kernel.

Mirrors tokamax's ``ple_layer`` flow:
  1. Read each request's 2-token n-gram context from its KV-pool block.
  2. Hash n-gram rows, gather from the lane-packed TP-sharded table, all-reduce.
  3. Project to key and value via ``ReplicatedLinear``.
  4. Run the fused ``ple_gate_conv`` kernel (norms, gate, dilated conv, residual,
     and in-place KV-pool state/context/checkpoint update).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

import torch
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.models.qwen4_exp.common.hyperconnection import GroupedGemmaRMSNorm
from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLEEmbeddingMethod,
    Qwen4ExpPLEFp8EmbeddingMethod,
)
from vllm.models.qwen4_exp.common.ple import PLEVocabParallelEmbedding
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.adapter.ple import (
    ple_gate_conv,
    read_ngram_context,
    scratch_pool,
    to_row_major,
    tpu_num_lanes,
)
from vllm_torchtpu.models.qwen4_exp.ops.ple import (
    PackedTableSpec,
    head_vocab_sizes,
    layer_multipliers,
    lookup_packed,
    ngram_ids,
    pack_table,
    ple_checkpoint_plan,
    ple_spec_read_blocks,
    token_requests,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from transformers import Qwen4ExpTextConfig
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig


class _PLEAttnMetadata(Protocol):
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    mamba_state_indices: torch.Tensor
    mamba_ckpt_indices: torch.Tensor | None
    mamba_slot_read_offsets: torch.Tensor | None
    mamba_request_distribution: torch.Tensor | None
    mamba_prefill_ckpt_offsets: torch.Tensor | None
    mamba_prefill_ckpt_indices: torch.Tensor | None


class PLEStep(NamedTuple):
    """Per-step KV pool view and request metadata for one PLE call."""

    pool: torch.Tensor
    block_ids: torch.Tensor  # [num_reqs] read state block of each request.
    write_block_ids: torch.Tensor | None  # [num_reqs] write block (-1 skips).
    has_history: torch.Tensor  # [num_reqs] the request has earlier tokens.
    query_start_loc: torch.Tensor  # [num_reqs + 1]
    checkpoint_block_ids: torch.Tensor | None
    checkpoint_offsets: torch.Tensor | None
    pages_per_block: int


class Qwen4ExpPLELayer(nn.Module):
    """Adds gated n-gram features, then a dilated short conv, to every stream."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        ple_layer_index: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        if config.ple_conv_kernel_size <= 1:
            raise NotImplementedError(
                "Qwen4Exp PLE on TPU needs ple_conv_kernel_size >= 2, got "
                f"{config.ple_conv_kernel_size}."
            )
        supported_ngram_size = 3
        if config.ngram_size != supported_ngram_size:
            raise NotImplementedError(
                "Qwen4Exp fused PLE on TPU only supports "
                f"ngram_size={supported_ngram_size}, got {config.ngram_size}."
            )
        conv_window = (config.ple_conv_kernel_size - 1) * config.ngram_size
        max_conv_window = 9
        if conv_window > max_conv_window:
            raise NotImplementedError(
                "Qwen4Exp fused PLE on TPU supports conv window <= "
                f"{max_conv_window}, got {conv_window} "
                f"(ple_conv_kernel_size={config.ple_conv_kernel_size}, "
                f"ngram_size={config.ngram_size})."
            )
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.conv_dilation = config.ngram_size
        hc_hidden = config.hidden_size * config.hc_count
        embed_dim = (
            config.hidden_size if config.ple_embed_dim is None else config.ple_embed_dim
        )
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            embed_dim,
            ple_layer_index,
            quant_config,
            prefix=f"{prefix}.ple_embedding",
        )
        self.key_proj = ReplicatedLinear(
            embed_dim,
            hc_hidden,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            embed_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        dtype = torch.get_default_dtype()
        self.norm_key, self.norm_query, self.norm_conv = (
            GroupedGemmaRMSNorm(
                hc_hidden, config.rms_norm_eps, config.hidden_size, dtype
            )
            for _ in range(3)
        )
        # Holds the checkpoint's [channels, 1, kernel] weight; ple_gate_conv runs
        # the conv and carries its window across steps.
        self.conv1d = nn.Conv1d(
            hc_hidden,
            hc_hidden,
            config.ple_conv_kernel_size,
            groups=hc_hidden,
            dilation=self.conv_dilation,
            bias=False,
            dtype=dtype,
        )

    def forward(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor, state: PLEStateCache
    ) -> torch.Tensor:
        """Returns hidden_states plus the PLE delta, and updates the state."""
        num_tokens, hc_hidden = hidden_states.shape
        if input_ids.shape[0] != num_tokens:
            raise ValueError(
                f"PLE got {input_ids.shape[0]} input ids for "
                f"{num_tokens} hidden states."
            )
        step = state.step(hidden_states)
        context = torch.where(
            step.has_history.view(-1, 1),
            read_ngram_context(
                pool=step.pool,
                block_ids=step.block_ids,
                pages_per_block=step.pages_per_block,
                hc_hidden=hc_hidden,
            ),
            self.ple_embedding.eos_token_id,
        )
        request, chunk_pos = token_requests(step.query_start_loc, num_tokens)
        embeddings = self.ple_embedding(input_ids, context, request, chunk_pos)
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        return ple_gate_conv(
            key=key,
            value=value,
            hidden_states=hidden_states,
            input_ids=input_ids,
            pool=step.pool,
            block_ids=step.block_ids,
            has_history=step.has_history,
            query_start_loc=step.query_start_loc,
            norm_weights=(
                self.norm_key.weight.view(self.hc_count, self.hidden_size),
                self.norm_query.weight.view(self.hc_count, self.hidden_size),
                self.norm_conv.weight.view(self.hc_count, self.hidden_size),
            ),
            conv_weight=self.conv1d.weight[:, 0, :],
            write_block_ids=step.write_block_ids,
            checkpoint_block_ids=step.checkpoint_block_ids,
            checkpoint_offsets=step.checkpoint_offsets,
            pages_per_block=step.pages_per_block,
            eos_token_id=self.ple_embedding.eos_token_id,
            conv_dilation=self.conv_dilation,
            rms_norm_eps=self.norm_conv.variance_epsilon,
        )


class PLEStateCache(nn.Module, MambaBase):
    """Owns one PLE layer's mamba cache slot in the shared GDN cache group."""

    def __init__(
        self,
        *,
        prefix: str,
        vllm_config: VllmConfig,
        state_spec_layer: MambaBase,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        # Tuple keeps state_spec_layer out of named_modules() / state_dict().
        self._state_spec_layer = (state_spec_layer,)
        cache_config = vllm_config.cache_config
        if (
            cache_config.kv_cache_layout is not None
            and cache_config.get_resolved_kv_cache_layout() is KVCacheLayout.LBHNC
        ):
            raise NotImplementedError(
                "Qwen4Exp fused PLE does not support the LBHNC (HND) KV cache "
                "layout; use VLLM_KV_CACHE_LAYOUT=NHD."
            )
        self._cache_config = cache_config
        self.kv_cache = (torch.tensor([]),)
        vllm_config.compilation_config.static_forward_context[prefix] = self

    def step(self, hidden_states: torch.Tensor) -> PLEStep:
        """This step's pool view and per-request metadata."""
        pool = self.kv_cache[0]
        if pool.numel() == 0:
            # Memory profiling runs before any KV cache exists.
            num_tokens = hidden_states.shape[0]
            device = hidden_states.device
            return PLEStep(
                pool=scratch_pool(hidden_states.shape[-1], device),
                block_ids=torch.ones(1, dtype=torch.int32, device=device),
                write_block_ids=None,
                has_history=torch.zeros(1, dtype=torch.bool, device=device),
                query_start_loc=num_tokens
                * torch.arange(2, dtype=torch.int32, device=device),
                checkpoint_block_ids=None,
                checkpoint_offsets=None,
                pages_per_block=1,
            )
        attn_metadata = get_forward_context().attn_metadata
        assert isinstance(attn_metadata, dict)
        metadata = cast("_PLEAttnMetadata", attn_metadata[self.prefix])
        query_start_loc = metadata.query_start_loc
        num_reqs = query_start_loc.numel() - 1
        query_lens = query_start_loc[1:] - query_start_loc[:-1]
        has_history = (metadata.seq_lens[:num_reqs] > query_lens) & (query_lens > 0)
        state_blocks = metadata.mamba_state_indices[:num_reqs]
        spec_ckpts = metadata.mamba_ckpt_indices
        prefill_offsets = metadata.mamba_prefill_ckpt_offsets
        prefill_ckpt: tuple[torch.Tensor, torch.Tensor] | None = None
        if prefill_offsets is not None:
            prefill_indices = metadata.mamba_prefill_ckpt_indices
            assert prefill_indices is not None
            p_offs = prefill_offsets[:num_reqs]
            p_ids = prefill_indices[:num_reqs]
            valid = (p_offs > 0) & (p_offs < query_lens) & (p_ids > 0)
            prefill_ckpt = (
                torch.where(valid, p_ids, -1),
                torch.where(valid, p_offs, 0),
            )
        if spec_ckpts is None:
            block_ids = state_blocks
            write_block_ids = torch.where(
                (query_lens > 0) & (state_blocks > 0), state_blocks, -1
            )
            if prefill_ckpt is None:
                checkpoint_block_ids = None
                checkpoint_offsets = None
            else:
                checkpoint_block_ids, checkpoint_offsets = prefill_ckpt
        else:
            slot_read_offsets = metadata.mamba_slot_read_offsets
            request_dist = metadata.mamba_request_distribution
            assert slot_read_offsets is not None and request_dist is not None
            block_ids = ple_spec_read_blocks(
                state_blocks, spec_ckpts[:num_reqs], slot_read_offsets
            )
            write_block_ids = torch.full_like(block_ids, -1)
            checkpoint_block_ids, checkpoint_offsets = ple_checkpoint_plan(
                spec_ckpts, query_lens, request_dist[0]
            )
            if prefill_ckpt is not None:
                p_ids_masked, p_offs_masked = prefill_ckpt
                checkpoint_block_ids = torch.cat(
                    [p_ids_masked.unsqueeze(1), checkpoint_block_ids], dim=1
                )
                checkpoint_offsets = torch.cat(
                    [p_offs_masked.unsqueeze(1), checkpoint_offsets], dim=1
                )
        return PLEStep(
            pool=pool,
            block_ids=block_ids,
            write_block_ids=write_block_ids,
            has_history=has_history,
            query_start_loc=query_start_loc,
            checkpoint_block_ids=checkpoint_block_ids,
            checkpoint_offsets=checkpoint_offsets,
            pages_per_block=self._pages_per_block(pool.shape[1]),
        )

    def _pages_per_block(self, page_tokens: int) -> int:
        block_size = self._cache_config.block_size
        if page_tokens <= 0 or block_size % page_tokens != 0:
            raise ValueError(
                f"PLE pool page size ({page_tokens}) must divide block_size "
                f"({block_size})."
            )
        return block_size // page_tokens

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return self._state_spec_layer[0].mamba_type

    def get_state_shape(self) -> Iterable[tuple[int, ...]]:
        return self._state_spec_layer[0].get_state_shape()

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return self._state_spec_layer[0].get_state_dtype()

    def get_cache_checkpoint_alignment(self) -> int | None:
        return self._state_spec_layer[0].get_cache_checkpoint_alignment()

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        return self._state_spec_layer[0].get_kv_cache_config(vllm_config)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self._state_spec_layer[0].get_attn_backend()


class Qwen4ExpNGramEmbedding(nn.Module):
    """Hashes each token's bigram and trigram into the TP-sharded PLE table."""

    layer_multipliers: torch.Tensor
    ngram_heads_vocab_sizes: torch.Tensor
    ngram_heads_offsets: torch.Tensor

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        ngram_heads = (config.ngram_size - 1) * config.heads_per_ngram
        if embedding_dim % ngram_heads:
            raise ValueError(
                f"ple_embed_dim ({embedding_dim}) must be divisible by the "
                f"{ngram_heads} n-gram heads."
            )
        if not isinstance(config.eos_token_id, int):
            raise TypeError(
                "Qwen4Exp PLE resets its n-gram history at a single EOS token, "
                f"but the text config has eos_token_id={config.eos_token_id!r}."
            )
        self.eos_token_id = config.eos_token_id
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.heads_per_ngram
        self.vocab_size = config.vocab_size
        self.split_ngram_parts = config.split_ngram_parts
        multipliers = layer_multipliers(
            config.vocab_size, config.ngram_size, ple_layer_index, config.seed
        )
        sizes = head_vocab_sizes(
            config.ngram_vocab_size_base, ngram_heads, ple_layer_index
        )
        offsets = [sum(sizes[:head]) for head in range(ngram_heads)]
        self.register_buffer("layer_multipliers", torch.tensor(multipliers))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(sizes))
        self.register_buffer("ngram_heads_offsets", torch.tensor(offsets))
        divisor = config.make_ngram_vocab_size_divisible_by
        table_prefix = f"{prefix}.ngram_embedding"
        ple_embedding_dtype = config.to_dict().get("ple_embedding_dtype")
        self.ngram_embedding = Qwen4ExpPLETable(
            math.ceil(sum(sizes) / divisor) * divisor,
            embedding_dim // ngram_heads,
            embedding_method=Qwen4ExpPLEEmbeddingMethod.from_quant_config(
                quant_config, table_prefix, ple_embedding_dtype
            ),
            padding_size=divisor,
            prefix=table_prefix,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        ngram_context: torch.Tensor,
        request: torch.Tensor,
        chunk_pos: torch.Tensor,
    ) -> torch.Tensor:
        if ngram_context.shape[-1] != self.ngram_size - 1:
            raise ValueError(
                f"ngram_context has {ngram_context.shape[-1]} tokens per "
                f"request; ngram_size={self.ngram_size} needs "
                f"{self.ngram_size - 1}."
            )
        ids = ngram_ids(
            input_ids,
            ngram_context,
            request,
            chunk_pos,
            multipliers=self.layer_multipliers,
            vocab_sizes=self.ngram_heads_vocab_sizes,
            offsets=self.ngram_heads_offsets,
            eos_token_id=self.eos_token_id,
            heads_per_ngram=self.heads_per_ngram,
        )
        return self.ngram_embedding(ids).flatten(-2)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the hash buffers, the table scale and the split table rows."""
        table = self.ngram_embedding
        table_is_fp8 = isinstance(table.embedding_method, Qwen4ExpPLEFp8EmbeddingMethod)
        shard_rows = math.ceil(table.org_vocab_size / self.split_ngram_parts)
        shard_prefix = "ngram_embedding.shard_"
        loaded: set[str] = set()
        for name, tensor in weights:
            loaded_name = name
            if name in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            ):
                buffer = self.get_buffer(name)
                if buffer.shape != tensor.shape:
                    raise ValueError(
                        f"{name} has shape {tuple(tensor.shape)} in the checkpoint "
                        f"but the config implies {tuple(buffer.shape)}."
                    )
                buffer.copy_(tensor)
            elif name == "ngram_embedding.weight_scale" and table_is_fp8:
                scale = table.get_parameter("weight_scale")
                scale.data.copy_(tensor.reshape(scale.shape))
            elif name.startswith(shard_prefix) and name.endswith(".weight"):
                index_text = name[len(shard_prefix) : -len(".weight")]
                if not index_text.isdigit():
                    raise ValueError(
                        f"Unexpected PLE table weight {name!r}; table shards are "
                        "named ngram_embedding.shard_<index>.weight."
                    )
                index = int(index_text)
                if index >= self.split_ngram_parts:
                    raise ValueError(
                        f"PLE table shard {index} is out of range for the "
                        f"config's split_ngram_parts={self.split_ngram_parts}."
                    )
                start = index * shard_rows
                rows = min(shard_rows, table.org_vocab_size - start)
                if tensor.shape != (rows, table.embedding_dim):
                    raise ValueError(
                        f"PLE table shard {index} has shape {tuple(tensor.shape)}; "
                        f"split_ngram_parts={self.split_ngram_parts} implies "
                        f"({rows}, {table.embedding_dim})."
                    )
                table.weight_loader(
                    table.get_parameter("weight"), tensor, checkpoint_start=start
                )
                loaded_name = "ngram_embedding.weight"
            else:
                raise ValueError(f"Unexpected PLE embedding weight {name!r}.")
            loaded.add(loaded_name)
        max_multiplier = int(self.layer_multipliers.max())
        if max_multiplier * (self.vocab_size - 1) > torch.iinfo(torch.int64).max:
            raise ValueError(
                f"PLE hash multiplier {max_multiplier} overflows int64 for a "
                f"vocabulary of {self.vocab_size} tokens."
            )
        return loaded


class Qwen4ExpPLETable(PLEVocabParallelEmbedding):
    """N-gram table split by rows across TP ranks and lane-packed at load time."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        embedding_method: Qwen4ExpPLEEmbeddingMethod,
        padding_size: int,
        prefix: str,
    ) -> None:
        super().__init__(
            num_embeddings,
            embedding_dim,
            padding_size=padding_size,
            prefix=prefix,
            quant_method=embedding_method,
        )
        self.embedding_method = embedding_method
        self.output_dtype = torch.get_default_dtype()
        self._packed_table: nn.Parameter | None = None
        self._packed_spec: PackedTableSpec | None = None

    def process_weights_after_loading(self) -> None:
        """Packs local rows on CPU into i32[ceil(N / K), lanes] and drops weight."""
        weight = self._parameters.get("weight")
        if weight is None:
            return
        device = weight.device
        num_lanes = tpu_num_lanes(device)
        pack_bytes = num_lanes * 4
        row_bytes = weight.shape[1] * weight.element_size()
        max_gather = torch.iinfo(torch.int32).max
        if row_bytes % 4 != 0 or row_bytes > pack_bytes:
            if weight.numel() > max_gather:
                raise ValueError(
                    f"Unpacked PLE table has {weight.numel()} elements, exceeding "
                    f"32-bit TPU gather limit {max_gather}."
                )
            init_logger(__name__).warning_once(
                "Leaving PLE table unpacked (shape=%s, dtype=%s) because its "
                "row width does not pack cleanly into %d int32 lanes.",
                tuple(weight.shape),
                weight.dtype,
                num_lanes,
            )
            return
        rows_per_pack = pack_bytes // row_bytes
        num_packs = (weight.shape[0] + rows_per_pack - 1) // rows_per_pack
        if num_packs * num_lanes > max_gather:
            raise ValueError(
                f"Packed PLE table has {num_packs * num_lanes} elements, exceeding "
                f"32-bit TPU gather limit {max_gather}."
            )
        # Pack on CPU after releasing the TPU parameter so the raw table and
        # padded buffers are never live on TPU HBM together.
        weight_host = weight.detach().cpu() if device.type == "tpu" else weight.detach()
        self.register_parameter("weight", None)
        del weight
        result = pack_table(weight_host, num_lanes=num_lanes)
        assert result is not None
        packed, spec = result
        del weight_host
        self._packed_table = nn.Parameter(
            to_row_major(packed, device=device), requires_grad=False
        )
        self._packed_spec = spec

    def allocate_embedding_weight(
        self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.empty(num_embeddings, embedding_dim, dtype=dtype)

    def local_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Rows owned by this rank; rows of other ranks come back as zeros."""
        start, end = self._vocab_bounds() if self.tp_size > 1 else (None, None)
        if self._packed_table is not None:
            assert self._packed_spec is not None
            raw, owned = lookup_packed(
                self._packed_table, ids, self._packed_spec, row_start=start, row_end=end
            )
            emb = self.embedding_method.dequantize(self, raw, self.output_dtype)
            if owned is not None:
                return torch.where(owned.unsqueeze(-1), emb, 0)
            return emb
        flat = ids.reshape(-1).long()
        owned = None
        if start is not None and end is not None:
            owned = (flat >= start) & (flat < end)
            flat = torch.where(owned, flat - start, 0)
        rows = self.embedding_method.embedding(self, flat)
        rows = self.embedding_method.dequantize(self, rows, self.output_dtype)
        if owned is not None:
            rows = rows.masked_fill(~owned.unsqueeze(-1), 0)
        return rows.reshape(*ids.shape, self.embedding_dim)

    def _vocab_bounds(self) -> tuple[int | torch.Tensor, int | torch.Tensor]:
        # vllm-torchtpu registers bounds as buffers so every TP rank compiles
        # the same graph; CPU tests without that patch fall back to ints.
        local_buffers = dict(self.named_buffers(recurse=False))
        return (
            local_buffers.get(
                "org_vocab_start_index", self.shard_indices.org_vocab_start_index
            ),
            local_buffers.get(
                "org_vocab_end_index", self.shard_indices.org_vocab_end_index
            ),
        )

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        rows = self.local_rows(input_)
        if self.tp_size > 1:
            rows = tensor_model_parallel_all_reduce(rows)
        return rows
