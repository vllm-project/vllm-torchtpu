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
"""MiMoV2ForCausalLM (MiMo-V2.x Flash / Pro text backbone) on TPU.

Reuses vLLM's `mimo_v2` model (MoE, MLP, decoder forward, weight loading) and
replaces what does not run on TPU:

- Attention runs on the Pallas RPA backend, which needs one head size for K
  and V: V (`v_head_dim`) is zero-padded to the QK head dim before attention
  and the output is sliced back. Zero V columns add nothing to the output.
  The layers run the model's own copy of the RPA v3 kernel (`adapter/attention.py`):
  sinks at head dim 192, every new token of a sliding-window prefill written
  to the cache, and KV blocks capped at the window.
- The fused fp8 `qkv_proj`, pre-sharded into `num_key_value_heads` chunks, is
  dequantized to bf16 for this rank's rows at load and served unquantized
  (`weights.py`); vLLM's fp8 resharding writes 128-row block scales that the
  TPU fp8 linear's refined block layout does not take.
- The omni encoders and speech embeddings are not loaded.

The routed experts (MXFP4 under `quant_method: fp8, store_dtype: mxfp4`) use
`VllmSplitMxfp4MoEMethod`, which `VllmFp8Config` chooses once `patch.py` has
installed `adapter/quantization.py`'s override.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    make_attention_sink,
)
from vllm.model_executor.models import mimo_v2 as upstream
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.v1.attention.backend import AttentionType

from .adapter.attention import use_mimo_v2_rpa_kernel
from .weights import NON_TEXT_PREFIXES, dequantize_fused_qkv_rows, fused_qkv_rank_rows


def _skip_quantization(quant_config: QuantizationConfig | None, prefix: str) -> None:
    """Serve the linear at `prefix` unquantized under the checkpoint's quant config."""
    ignored = getattr(quant_config, "ignored_layers", None)
    if ignored is not None and prefix not in ignored:
        ignored.append(prefix)


class MiMoV2Attention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        v_scale: float | None,
        sliding_window: int | None,
        has_sink: bool,
        rope_theta: float,
        partial_rotary_factor: float,
        max_position_embeddings: int,
        attention_bias: bool,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        self.total_num_kv_heads = num_kv_heads
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = max(1, num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.q_size = self.num_heads * head_dim
        self.k_size = self.num_kv_heads * head_dim
        self.v_size = self.num_kv_heads * v_head_dim
        self.v_scale = v_scale

        _skip_quantization(quant_config, f"{prefix}.qkv_proj")
        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            head_dim,
            num_heads,
            num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            v_head_size=v_head_dim,
        )
        if self.qkv_proj.weight.element_size() == 1:
            raise ValueError(
                f"{prefix}.qkv_proj must be unquantized: its fp8 checkpoint is "
                "dequantized at load"
            )
        self.o_proj = RowParallelLinear(
            num_heads * v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=True,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=head_dim,
            max_position=max_position_embeddings,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": rope_theta,
                "partial_rotary_factor": partial_rotary_factor,
            },
        )
        self.attention_sink_bias = (
            make_attention_sink(self.num_heads) if has_sink else None
        )
        self.attn = Attention(
            self.num_heads,
            head_dim,
            head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            attn_type=AttentionType.DECODER,
            prefix=f"{prefix}.attn",
            sinks=self.attention_sink_bias,
        )
        use_mimo_v2_rpa_kernel(self.attn)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.k_size, self.v_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        if self.v_scale is not None:
            v = v * self.v_scale
        num_tokens = v.shape[0]
        pad = self.head_dim - self.v_head_dim
        if pad:
            v = nn.functional.pad(v.view(num_tokens, self.num_kv_heads, -1), (0, pad))
            v = v.reshape(num_tokens, self.k_size)
        attn_output = self.attn(q, k, v)
        if pad:
            attn_output = attn_output.view(num_tokens, self.num_heads, self.head_dim)
            attn_output = attn_output[..., : self.v_head_dim].reshape(num_tokens, -1)
        output, _ = self.o_proj(attn_output)
        return output


def attention_geometry(config, *, is_swa: bool) -> dict:
    """MiMoV2Attention arguments that differ between SWA and full-attention layers."""
    rope_theta = getattr(config, "rope_theta", 1000000)
    if is_swa:
        head_dim = config.swa_head_dim
        return dict(
            num_heads=config.swa_num_attention_heads,
            num_kv_heads=config.swa_num_key_value_heads,
            head_dim=head_dim,
            v_head_dim=getattr(config, "swa_v_head_dim", None) or head_dim,
            sliding_window=config.sliding_window_size,
            has_sink=getattr(config, "add_swa_attention_sink_bias", False),
            rope_theta=getattr(config, "swa_rope_theta", rope_theta),
        )
    head_dim = config.head_dim
    return dict(
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        head_dim=head_dim,
        v_head_dim=getattr(config, "v_head_dim", None) or head_dim,
        sliding_window=None,
        has_sink=getattr(config, "add_full_attention_sink_bias", False),
        rope_theta=rope_theta,
    )


class MiMoV2DecoderLayer(upstream.MiMoV2FlashDecoderLayer):
    """Upstream decoder layer (forward, layer-type checks) with the TPU attention."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_id = extract_layer_index(prefix)
        # cache_config.sliding_window holds MiMo's SWA window; full-attention
        # layers would otherwise fall back to it in Attention.
        vllm_config.cache_config.sliding_window = None
        self.self_attn = MiMoV2Attention(
            hidden_size=config.hidden_size,
            v_scale=getattr(config, "attention_value_scale", None),
            partial_rotary_factor=getattr(config, "partial_rotary_factor", 1.0),
            max_position_embeddings=getattr(config, "max_position_embeddings", 32768),
            attention_bias=config.attention_bias,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.self_attn",
            **attention_geometry(config, is_swa=self.is_compressed_softmax_layer()),
        )
        self.is_layer_sparse = self.is_moe_layer(self.layer_id)
        if self.is_layer_sparse:
            self.mlp = upstream.MiMoV2MoE(
                vllm_config=vllm_config, prefix=f"{prefix}.mlp"
            )
        else:
            self.mlp = upstream.MiMoV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.layernorm_epsilon)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.layernorm_epsilon
        )


@support_torch_compile
class MiMoV2Model(upstream.MiMoV2Model):
    """Upstream model (forward, expert mapping, weight loading) with TPU layers."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config.get_text_config()
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.vocab_size = config.vocab_size
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MiMoV2DecoderLayer(vllm_config=vllm_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.layernorm_epsilon)
        else:
            self.norm = PPMissingLayer()

    def _try_load_fp8_qkv_proj(
        self,
        name: str,
        tensor: torch.Tensor,
        fp8_qkv_proj_dict: dict[str, dict[str, torch.Tensor]],
        params_dict: dict[str, nn.Parameter],
        loaded_params: set[str],
        tp_rank: int,
        tp_size: int,
    ) -> bool:
        """Load a fused fp8 qkv_proj (weight + block scale) as this rank's bf16 rows.

        Called by the upstream `load_weights` for every checkpoint tensor;
        returns whether `tensor` was consumed.
        """
        is_weight = (
            name.endswith("qkv_proj.weight") and tensor.dtype == torch.float8_e4m3fn
        )
        if not (is_weight or name.endswith("qkv_proj.weight_scale_inv")):
            return False
        if is_pp_missing_parameter(name, self):
            return True
        prefix, kind = name.rsplit(".", 1)
        if f"{prefix}.weight" not in params_dict:
            # Layer absent from this instance, e.g. truncated num_hidden_layers.
            return True
        # The pair can straddle two load_weights calls (see upstream), so the
        # dict lives on the model.
        entry = fp8_qkv_proj_dict.setdefault(prefix, {})
        entry[kind] = tensor
        if "weight" not in entry or "weight_scale_inv" not in entry:
            return True
        del fp8_qkv_proj_dict[prefix]

        attn = self.get_submodule(prefix.rsplit(".", 1)[0])
        rows = fused_qkv_rank_rows(
            num_heads=attn.total_num_heads,
            num_kv_heads=attn.total_num_kv_heads,
            head_dim=attn.head_dim,
            v_head_dim=attn.v_head_dim,
            ckpt_tp=self.config.num_key_value_heads,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        block_size = getattr(self.quant_config, "weight_block_size", None)
        if not block_size or block_size[0] != block_size[1]:
            raise ValueError(
                f"{prefix}: fused fp8 qkv_proj needs square block scales, "
                f"got weight_block_size={block_size}"
            )
        param = params_dict[f"{prefix}.weight"]
        weight = dequantize_fused_qkv_rows(
            entry["weight"],
            entry["weight_scale_inv"],
            rows,
            ckpt_tp=self.config.num_key_value_heads,
            block=block_size[0],
            out_dtype=param.dtype,
        )
        default_weight_loader(param, weight)
        loaded_params.add(f"{prefix}.weight")
        return True


class MiMoV2ForCausalLM(upstream.MiMoV2ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = MiMoV2Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self, ignore_unexpected_prefixes=list(NON_TEXT_PREFIXES)
        )
        return loader.load_weights(weights)
