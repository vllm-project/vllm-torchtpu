# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
#
# Adapted from vLLM v0.34.0 vllm/models/beam/nvidia/dflash2.py
"""DFlash2 draft model for Beam targets on TPU.

Follows the module structure and parameter names of upstream
vllm/models/beam/nvidia/dflash2.py (vLLM v0.34.0) so checkpoints load unchanged.
Imports ``DFlash2BeamMLP`` from upstream directly, shares ``grouped_conv``,
``DFlashGroupedConv``, and ``CandidateSelector`` from
``spec_decode.dflash2_layers``, and uses Beam's ``ops`` for the upstream
kernels' FP32 math and rounding.
"""

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    maybe_prefix,
)
from vllm.models.beam.nvidia.dflash2 import (
    DFlash2BeamMLP,
)
from vllm.models.beam.nvidia.dflash2 import (
    DFlash2BeamModel as UpstreamDFlash2BeamModel,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig

from vllm_torchtpu.layers.adapter.sample.distributed_sampling import (
    _STAGE1_BLOCK,
    CANDIDATES_PER_SHARD,
    _extract_candidates,
    _mask_shard_padding,
)
from vllm_torchtpu.layers.core.attention_metadata import AttentionMetadata
from vllm_torchtpu.models.beam import ops
from vllm_torchtpu.spec_decode.dflash2_layers import (
    CandidateSelector,
    DFlashGroupedConv,
    grouped_conv,
)
from vllm_torchtpu.utils import fresh_buffer

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.attention import PallasAttentionBackendImpl


def _draft_config(vllm_config: VllmConfig) -> PretrainedConfig:
    assert vllm_config.speculative_config is not None
    return vllm_config.speculative_config.draft_model_config.hf_config


def conv_residual_norm(
    hidden: torch.Tensor,
    coefficients: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    block_size: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finish grouped convolution, update residual, and apply RMSNorm.

    Reproduces ``_conv_residual_norm_kernel`` in
    ``vllm/models/beam/nvidia/dflash2_conv_ops.py``, returning a fresh
    ``new_residual`` instead of mutating ``residual`` in-place for XLA
    fullgraph compilation. Bit-exact vs the unfused kernel; CUDA's kernel uses
    ``tl.fma`` for taps >= 1, so rare cancellation diffs can occur.

    Returns:
        ``(normalized, new_residual)`` in ``hidden.dtype``.
    """
    assert residual.dtype == hidden.dtype, (residual.dtype, hidden.dtype)
    assert residual.shape == hidden.shape, (residual.shape, hidden.shape)
    assert weight.shape == (hidden.shape[-1],), (weight.shape, hidden.shape)
    convolved = grouped_conv(hidden, coefficients, base, block_size, group_size)
    new_residual = (convolved.float() + residual.float()).to(residual.dtype)
    return ops.beam_rms_norm(new_residual, weight, eps), new_residual


class DFlash2BeamAttention(nn.Module):
    """Non-causal sliding-window attention of the query block.

    Draft layers stay unquantized BF16 under a quantized target, as upstream's.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: PretrainedConfig,
        layer_idx: int,
        params_dtype: torch.dtype,
        prefix: str,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        total_num_heads = config.num_attention_heads
        total_num_kv_heads = config.num_key_value_heads
        # Shards whole KV heads; upstream's KV-head replication for TP above
        # the KV head count is not ported. Q heads are a multiple of KV heads,
        # so dividing KV heads implies Q heads divide too.
        if total_num_kv_heads % tp_size != 0 or total_num_heads % tp_size != 0:
            valid_tp_sizes = [
                n
                for n in range(1, total_num_kv_heads + 1)
                if total_num_kv_heads % n == 0 and total_num_heads % n == 0
            ]
            raise NotImplementedError(
                "DFlash2 Beam drafter on TPU requires tensor_parallel_size to divide "
                f"num_key_value_heads ({total_num_kv_heads}) and num_attention_heads "
                f"({total_num_heads}): use tensor_parallel_size in {valid_tp_sizes}, "
                f"got {tp_size}."
            )
        if config.layer_types[layer_idx] != "sliding_attention" or config.is_causal:
            raise ValueError(
                f"DFlash2 drafter layer {layer_idx} must be non-causal "
                f"sliding_attention, got layer_type={config.layer_types[layer_idx]!r}, "
                f"is_causal={config.is_causal}."
            )
        # Qwen3Config drops sliding_window unless use_sliding_window is set,
        # which would silently turn every draft layer into full attention.
        if config.sliding_window is None:
            raise ValueError(
                "The Beam DFlash2 drafter's layers are sliding-window, but its "
                "config resolves sliding_window to None; set "
                '"use_sliding_window": true in the drafter\'s config.json.'
            )
        rope_type = (config.rope_parameters or {}).get("rope_type", "default")
        if rope_type != "default":
            raise NotImplementedError(
                "DFlash2 Beam drafter on TPU supports only default RoPE, got "
                f"rope_type={rope_type!r}; sizing the cache to max_model_len is "
                "exact only for unscaled RoPE."
            )
        self.causal = False
        self.num_heads = total_num_heads // tp_size
        self.num_kv_heads = total_num_kv_heads // tp_size
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.rms_norm_eps = config.rms_norm_eps

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            total_num_heads,
            total_num_kv_heads,
            bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "qkv_proj"),
        )
        self.o_proj = RowParallelLinear(
            total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "o_proj"),
        )
        # Weight holders only, as in the target: ops applies them.
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=min(
                config.max_position_embeddings,
                vllm_config.model_config.max_model_len,
            ),
            is_neox_style=True,
            rope_parameters=config.rope_parameters,
            dtype=params_dtype,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=None,
            per_layer_sliding_window=config.sliding_window,
            prefix=maybe_prefix(prefix, "attn"),
        )

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = ops.beam_qk_norm_rope(
            q,
            k,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            eps=self.rms_norm_eps,
            positions=positions,
            rotary_emb=self.rotary_emb,
        )
        out, _ = self.o_proj(self.attn(q, k, v))
        return out


class DFlash2BeamDecoderLayer(nn.Module):
    """Takes the normalized input and returns the next layer's normalized input
    and the residual stream; each sublayer is wrapped in grouped convolutions.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: PretrainedConfig,
        layer_idx: int,
        prefix: str,
    ) -> None:
        super().__init__()
        draft_config = config.dflash_config
        spec_config = vllm_config.speculative_config
        assert spec_config is not None
        assert spec_config.num_speculative_tokens is not None
        params_dtype = vllm_config.model_config.dtype
        assert isinstance(params_dtype, torch.dtype), params_dtype

        self.rms_norm_eps = config.rms_norm_eps
        self.self_attn = DFlash2BeamAttention(
            vllm_config,
            config,
            layer_idx,
            params_dtype,
            maybe_prefix(prefix, "self_attn"),
        )
        self.mlp = DFlash2BeamMLP(
            config.hidden_size, config.intermediate_size, maybe_prefix(prefix, "mlp")
        )
        # Weight holders only (`ops` reads their weights): `forward` takes
        # `next_norm_weight` so each layer fuses the next layer's `input_layernorm`.
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

        def make_conv(name: str) -> DFlashGroupedConv:
            return DFlashGroupedConv(
                config.hidden_size,
                int(draft_config["conv_kernel_size"]),
                int(draft_config["conv_group_size"]),
                # Query tokens per request: the anchor plus the mask tokens.
                1 + spec_config.num_speculative_tokens,
                params_dtype,
                prefix=maybe_prefix(prefix, name),
            )

        self.attention_conv = make_conv("attention_conv")
        self.mlp_conv = make_conv("mlp_conv")

    def _finish(
        self,
        conv: DFlashGroupedConv,
        x: torch.Tensor,
        coefficients: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return conv_residual_norm(
            x,
            coefficients,
            conv.base_kernel[1],
            residual,
            norm_weight,
            self.rms_norm_eps,
            conv.block_size,
            conv.group_size,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        next_norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states, residual = self._finish(
            self.attention_conv,
            self.self_attn(positions, x),
            coefficients,
            residual,
            self.post_attention_layernorm.weight,
        )
        x, coefficients = self.mlp_conv.prepare(hidden_states)
        return self._finish(
            self.mlp_conv, self.mlp(x), coefficients, residual, next_norm_weight
        )


class DFlash2BeamModel(nn.Module):
    # Kept on the inner model rather than the causal LM, as upstream: the draft
    # shares the target's quant_config object, and vLLM applies a causal LM's
    # mapper to it in place.
    hf_to_vllm_mapper = UpstreamDFlash2BeamModel.hf_to_vllm_mapper

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = _draft_config(vllm_config)
        draft_config = config.dflash_config
        for key in (
            "input_embedding_scale",
            "attention_value_scale",
            "output_multiplier",
        ):
            value = draft_config.get(key)
            if value is not None and (isinstance(value, bool) or float(value) != 1.0):
                raise NotImplementedError(
                    f"DFlash2 Beam drafter on TPU does not support {key}={value!r}; "
                    "only the default (1.0 or unset) is implemented."
                )
        top_k = int(draft_config["selector_top_k"])
        if top_k > CANDIDATES_PER_SHARD:
            raise NotImplementedError(
                "DFlash2 Beam drafter on TPU supports selector_top_k <= "
                f"{CANDIDATES_PER_SHARD}, got {top_k}."
            )
        params_dtype = vllm_config.model_config.dtype
        assert isinstance(params_dtype, torch.dtype), params_dtype
        self.config = config

        # Replaced by the target's embedding when the proposer loads the draft.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        # Numbered after the target's layers so KV-cache layer keys stay distinct.
        self.layers = nn.ModuleList(
            [
                DFlash2BeamDecoderLayer(
                    vllm_config,
                    config,
                    layer_idx,
                    prefix=maybe_prefix(prefix, f"layers.{start_layer_id + layer_idx}"),
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.fc = ReplicatedLinear(
            config.hidden_size * len(draft_config["target_layer_ids"]),
            config.hidden_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "fc"),
            return_bias=False,
        )
        self.hidden_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            rank=int(draft_config["selector_rank"]),
            top_k=top_k,
            params_dtype=params_dtype,
            prefix=maybe_prefix(prefix, "candidate_selector"),
        )
        self._context_kv_weight: torch.Tensor
        self._context_k_norm_weight: torch.Tensor

    def _layers(self) -> Sequence[DFlash2BeamDecoderLayer]:
        return cast(Sequence[DFlash2BeamDecoderLayer], self.layers)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def build_context_kv_weights(self) -> None:
        """Stacks every layer's K/V projection ``[hidden, L*2*kv]`` and K-norm weights.

        Uses ``fresh_buffer`` so ``torch_tpu`` gets a contiguous own-storage
        buffer rather than a ``.T`` view (upstream ``refill_derived``) or an
        aliased ``copy_``.
        """
        attns = [layer.self_attn for layer in self._layers()]
        kv_weights = []
        for attn in attns:
            weight = attn.qkv_proj.weight
            assert isinstance(weight, torch.Tensor)
            assert weight.shape == (
                attn.q_size + 2 * attn.kv_size,
                attn.qkv_proj.input_size,
            ), weight.shape
            kv_weights.append(weight[attn.q_size :])
        self._context_kv_weight = fresh_buffer(torch.cat(kv_weights).T)
        self._context_k_norm_weight = fresh_buffer(
            torch.stack([attn.k_norm.weight for attn in attns])
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns the final-normed hidden states of every query token."""
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        layers = self._layers()
        residual = inputs_embeds
        hidden_states = ops.beam_rms_norm(
            inputs_embeds,
            layers[0].input_layernorm.weight,
            layers[0].input_layernorm.variance_epsilon,
        )
        next_norm_weights = [layer.input_layernorm.weight for layer in layers[1:]]
        next_norm_weights.append(self.norm.weight)
        for layer, next_norm_weight in zip(layers, next_norm_weights, strict=True):
            hidden_states, residual = layer(
                positions, hidden_states, residual, next_norm_weight
            )
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )


class DFlash2BeamForCausalLM(nn.Module):
    """Beam DFlash2 drafter entry point (``DFlash2BeamDraftModel``)."""

    speculator_config_class = DFlash2SpeculatorConfig
    # The checkpoint ships neither, so the proposer aliases the target's.
    has_own_embed_tokens = False
    has_own_lm_head = False
    # Full vocabulary: draft ids are target ids.
    draft_id_to_target_id = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.config = _draft_config(vllm_config)
        self.model = DFlash2BeamModel(
            vllm_config=vllm_config,
            start_layer_id=vllm_config.model_config.get_total_num_hidden_layers(),
            prefix=maybe_prefix(prefix, "model"),
        )
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size,
            soft_cap=float(self.config.dflash_config["final_logit_softcapping"]),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, inputs_embeds)

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Projects the concatenated target-layer states to the drafter's width."""
        expected = self.model.fc.input_size
        if hidden_states.shape[-1] != expected:
            raise ValueError(
                f"The DFlash2 drafter expects {expected} concatenated target "
                f"features but received {hidden_states.shape[-1]}; its "
                "target_layer_ids do not match what the target captures."
            )
        return self.model.fc(hidden_states)

    def tpu_precompute_and_store_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        draft_md_tuple: tuple[AttentionMetadata, ...],
    ) -> torch.Tensor:
        """Writes every draft layer's context K/V into its KV cache.

        Returns the normed context states for the proposer to synchronize on.
        """
        model = self.model
        layers = model._layers()
        attn0 = layers[0].self_attn
        normed = ops.beam_rms_norm(
            self.combine_hidden_states(target_hidden),
            model.hidden_norm.weight,
            model.hidden_norm.variance_epsilon,
        )
        num_tokens = normed.shape[0]
        kv = torch.matmul(normed, model._context_kv_weight).view(
            num_tokens, len(layers), 2, attn0.num_kv_heads, attn0.head_dim
        )
        keys, values = ops.context_kv(
            kv,
            model._context_k_norm_weight,
            eps=attn0.k_norm.variance_epsilon,
            positions=positions,
            rotary_emb=attn0.rotary_emb,
        )
        # TODO(#4610): drop dummy_query once hd64, batched RPA, block-major,
        # PCP, non-draft DCP, and KV-sharing layers also expose kv_update_only;
        # those paths still run full attention and discard the output.
        dummy_query = torch.zeros(
            (num_tokens, attn0.num_heads, attn0.head_dim),
            dtype=normed.dtype,
            device=normed.device,
        )
        for layer, key, value, metadata in zip(
            layers, keys, values, draft_md_tuple, strict=True
        ):
            attn = layer.self_attn.attn
            attn_impl = cast("PallasAttentionBackendImpl", attn.impl)
            attn_impl.forward(
                layer=cast(AttentionLayer, attn),
                query=dummy_query,
                key=key,
                value=value,
                kv_cache=attn.kv_cache,
                attn_metadata=metadata,
                output=None,
                kv_update_only=attn_impl.has_kv_update_only_kernel,
            )
        return normed

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.model._layers()]

    def get_draft_attn_causal(self) -> list[bool]:
        """Per-layer causality, aligned with ``get_draft_kv_cache_layer_names``."""
        return [layer.self_attn.causal for layer in self.model._layers()]

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Top-k candidate ids and their softcapped FP32 logits per position."""
        head = self.lm_head
        processor = self.logits_processor
        if head.shard_indices.num_added_elements > 0:
            raise NotImplementedError(
                "DFlash2 Beam candidate selection does not support added vocabulary "
                "elements on lm_head."
            )
        if head.org_vocab_size > processor.org_vocab_size:
            raise NotImplementedError(
                "DFlash2 Beam candidate selection requires lm_head.org_vocab_size "
                f"({head.org_vocab_size}) <= logits_processor.org_vocab_size "
                f"({processor.org_vocab_size})."
            )
        assert processor.scale == 1.0, processor.scale
        vocab_start = head.org_vocab_start_index
        num_padding = head.num_org_vocab_padding
        assert isinstance(vocab_start, torch.Tensor) and isinstance(
            num_padding, torch.Tensor
        )
        top_k = self.model.candidate_selector.top_k
        logits = processor._apply_head(head, hidden_states, head.bias)
        # Replicated draft heads can swap in an unpadded (org_vocab, hidden)
        # weight without updating num_org_vocab_padding.
        if not (head.tp_size == 1 and logits.shape[-1] == head.org_vocab_size):
            logits = _mask_shard_padding(logits, num_padding.to(torch.int32))
        values, ids = _extract_candidates(logits, vocab_start.to(torch.int32))
        if head.tp_size > 1:
            rows, width = values.shape
            packed = torch.cat([values.float().view(torch.int32), ids], dim=-1)
            gathered = tensor_model_parallel_all_gather(packed, dim=-1).reshape(
                rows, head.tp_size, 2 * width
            )
            values = gathered[:, :, :width].reshape(rows, -1).view(torch.float32)
            ids = gathered[:, :, width:].reshape(rows, -1)
        else:
            values = values.float()
        values, selected = torch.topk(values, top_k, dim=-1)
        ids = ids.gather(-1, selected).to(torch.int64)
        if processor.soft_cap is not None:
            values = torch.tanh(values / processor.soft_cap) * processor.soft_cap
        return ids, values

    def candidate_head_hbm_bytes(self, drafts: int, head_bytes: int) -> int:
        """Peak transient bytes of ``compute_candidates`` (two-stage top-k)."""
        vocab = self.lm_head.num_embeddings_per_partition
        tp_size = self.lm_head.tp_size
        int32_bytes = torch.int32.itemsize
        # Logits live alongside the masked copy in _mask_shard_padding.
        mask_bytes = 2 * vocab * head_bytes
        # Packed (float32, int32) all-gather plus final FP32 top-k workspace.
        cand_width = min(vocab, CANDIDATES_PER_SHARD)
        final_bytes = tp_size * cand_width * 4 * int32_bytes
        topk_ws = 2 * head_bytes + 2 * int32_bytes
        if vocab <= CANDIDATES_PER_SHARD:
            return drafts * max(mask_bytes + vocab * int32_bytes, final_bytes)
        stage2 = CANDIDATES_PER_SHARD * _STAGE1_BLOCK
        if vocab <= stage2:
            return drafts * max(mask_bytes, vocab * topk_ws, final_bytes)
        num_blocks = cdiv(vocab, _STAGE1_BLOCK)
        padded = num_blocks * _STAGE1_BLOCK
        pad_bytes = (
            (vocab + padded) * head_bytes if padded != vocab else vocab * head_bytes
        )
        stage1_bytes = padded * head_bytes + num_blocks * topk_ws
        gather_bytes = (padded + stage2) * head_bytes
        stage2_bytes = stage2 * topk_ws
        return drafts * max(
            mask_bytes, pad_bytes, stage1_bytes, gather_bytes, stage2_bytes, final_bytes
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = {f"model.{name}" for name in self.model.load_weights(weights)}
        # Aliased to the target's after loading.
        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}

    def process_weights_after_loading(self) -> None:
        """Runs after loading, for real and dummy weights alike."""
        self.model.build_context_kv_weights()
