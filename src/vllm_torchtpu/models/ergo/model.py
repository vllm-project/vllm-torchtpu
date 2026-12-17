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
"""Ergo text model on TPU, with TP-sharded dense weights, DP attention and EP
experts.

Reference: transformers v5.25.0 ``models/ergo/modeling_ergo.py``
(``ErgoAttention``, ``ErgoDecoderLayer``, ``ErgoModel``, ``ErgoForCausalLM``)
and its checkpoint renames in ``conversion_mapping.py``; upstream vLLM serves
the model with CUDA kernels in vllm-project/vllm#71117.

TPU changes:

- Modules keep the released checkpoint's names (``layers.N.attention.wqkv``,
  ``feed_forward``, ``post_attention_residual.scale``, ...), so only the
  top-level names, the router and the ``[in, out]`` shared-expert weights are
  mapped at load.
- The residual stream is FP32; projections run in the model dtype. Norms, the
  q/k RoPE and the residual gates are unfused FP32 (``layers``).
- Sliding-window layers use vLLM's FP32 rotary embedding (interleaved pairs);
  global layers have no position encoding.
- Supports TP, DP attention and EP; no PP, context parallelism, EPLB or LoRA.
  Experts are sharded by EP only, so more than one rank requires
  ``--enable-expert-parallel``.
"""

import re
from collections.abc import Iterable
from typing import Any, cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.sequence import IntermediateTensors

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
)

from .config import ErgoConfig
from .fused_qkv_postproc import (
    precompute_interleaved_rope_cos_sin_128,
    register_ergo_fused_qkv_rpa_op,
    run_ergo_fused_qkv_rpa,
)
from .fused_residual_norm import (
    can_use_fused_residual_norm,
    fused_residual_norm,
    fused_residual_norm_enabled,
    register_fused_residual_norm_ops,
)
from .layers import ErgoResidualGate, ErgoRMSNorm
from .moe import ErgoMLP, ErgoMoE
from .ops.sp_fp8_ag import all_gather_tokens_fp8_wire, prebuild_sp_fp8_ag_ops
from .placement import load_ergo_ep_placement

_STACKED_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

# Checkpoint tensors stored [in_features, out_features].
_IN_OUT_SUFFIXES = (".gate_kernel", ".shared_up_proj", ".shared_down_proj")
# Stacked [experts, ...] tensors of the routed experts and their block scales.
_STACKED_EXPERT_SUFFIXES = (
    ".feed_forward.up_proj",
    ".feed_forward.down_proj",
    ".feed_forward.up_proj_scale",
    ".feed_forward.down_proj_scale",
)
_DECODE_SP_MIN_TOKENS_PER_RANK = 16


def _use_ergo_sequence_parallel(num_tokens: int | torch.SymInt, tp_size: int) -> bool:
    """Whether Ergo uses sequence parallelism for ``num_tokens`` across ``tp_size``."""
    if not envs.VLLM_TPU_ERGO_DECODE_SP:
        return dense_sequence_parallel.use_sequence_parallel(num_tokens, tp_size)
    min_per_rank = min(
        dense_sequence_parallel.MIN_TOKENS_PER_RANK,
        _DECODE_SP_MIN_TOKENS_PER_RANK,
    )
    return (
        shape_variants.can_branch_on_token_count()
        and num_tokens % tp_size == 0
        and num_tokens // tp_size >= min_per_rank
    )


class ErgoAttention(nn.Module):
    """GQA with per-head q/k RMSNorm."""

    def __init__(
        self, config: ErgoConfig, vllm_config: VllmConfig, layer_idx: int, prefix: str
    ):
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.tp_size = tp
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads // tp
        self.num_kv_heads = max(1, config.num_key_value_heads // tp)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        dense = VllmUnquantizedConfig()
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            config.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=dense,
            prefix=f"{prefix}.wqkv",
        )
        self.wo = RowParallelLinear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=dense,
            prefix=f"{prefix}.wo",
        )
        self.q_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(config.head_dim, config.rms_norm_eps)
        is_local = config.is_local_layer(layer_idx)
        self.rotary_emb = (
            get_rope(
                config.head_dim,
                vllm_config.model_config.max_model_len,
                is_neox_style=False,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": config.rope_theta,
                },
                dtype=torch.float32,
            )
            if is_local
            else None
        )
        scale = config.head_dim**-0.5
        if not is_local and config.global_attention_scale is not None:
            scale *= config.global_attention_scale
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scale,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            # vLLM's window counts the current token, as the checkpoint's does.
            per_layer_sliding_window=config.local_attention_window
            if is_local
            else None,
            prefix=f"{prefix}.attn",
        )

    def _build_attn_op(self) -> Any:
        return register_ergo_fused_qkv_rpa_op(
            self.attn,
            self.q_norm,
            self.k_norm,
            self.rotary_emb,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        )

    @property
    def attn_op(self) -> Any:
        if "_attn_op_instance" not in self.__dict__:
            self._attn_op_instance = self._build_attn_op()
        return self._attn_op_instance

    def forward(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
        *,
        reduce_results: bool = True,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        qkv, _ = self.wqkv(x)
        attn_op_handle = self.__dict__.get("_attn_op_instance")
        out = (
            run_ergo_fused_qkv_rpa(
                attn_op_handle,
                qkv,
                positions,
                self.q_norm,
                self.k_norm,
                self.rotary_emb,
                self.attn,
                rope_cos_sin=rope_cos_sin,
            )
            if attn_op_handle is not None
            else None
        )
        if out is None:
            q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q = self.q_norm(q.reshape(-1, self.num_heads, self.head_dim))
            k = self.k_norm(k.reshape(-1, self.num_kv_heads, self.head_dim))
            if self.rotary_emb is not None:
                # FP32 inputs keep the FP32 cos/sin table; round once afterwards.
                q, k = self.rotary_emb(positions, q.float(), k.float())
                q, k = q.to(x.dtype), cast(torch.Tensor, k).to(x.dtype)
            out = self.attn(q.flatten(1), k.flatten(1), v)
        partial = self.wo(out)[0]
        if reduce_results and self.tp_size > 1:
            return tensor_model_parallel_all_reduce(partial)
        return partial


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self, config: ErgoConfig, vllm_config: VllmConfig, layer_idx: int, prefix: str
    ):
        super().__init__()
        self.dtype = cast(torch.dtype, vllm_config.model_config.dtype)
        hidden_size, eps = config.hidden_size, config.rms_norm_eps
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config, vllm_config, layer_idx, f"{prefix}.attention"
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidualGate(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward: ErgoMoE | ErgoMLP
        if config.is_moe_layer(layer_idx):
            self.feed_forward = ErgoMoE(
                config,
                self.dtype,
                f"{prefix}.feed_forward",
                use_ep=vllm_config.parallel_config.enable_expert_parallel,
                quantization=vllm_config.model_config.quantization,
                moe_layer_idx=layer_idx - config.num_dense_blocks,
            )
        else:
            self.feed_forward = ErgoMLP(config, f"{prefix}.feed_forward")
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidualGate(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        stream: torch.Tensor,
        *,
        sequence_parallel: bool = False,
        num_tokens: int | torch.SymInt | None = None,
        attn_in: torch.Tensor | None = None,
        next_norm_weight: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Maps the FP32 residual stream to the next layer's."""
        if attn_in is None:
            attn_in = self.attention_norm(stream, out_dtype=self.dtype)
        if sequence_parallel:
            assert num_tokens is not None
            attn_in = (
                all_gather_tokens_fp8_wire(attn_in, num_tokens)
                if envs.VLLM_TPU_ERGO_SP_FP8_AG
                else dense_sequence_parallel.all_gather_tokens(attn_in, num_tokens)
            )
            attn_partial = self.attention(
                positions, attn_in, reduce_results=False, rope_cos_sin=rope_cos_sin
            )
            branch = tensor_model_parallel_reduce_scatter(attn_partial.contiguous(), 0)
        else:
            branch = self.attention(positions, attn_in, rope_cos_sin=rope_cos_sin)
        if can_use_fused_residual_norm(branch, self.post_attention_norm.eps):
            stream, ffn_in = fused_residual_norm(
                branch,
                stream,
                self.post_attention_norm.weight,
                self.post_attention_residual.branch_coeff,
                self.post_attention_residual.residual_coeff,
                self.ffn_norm.weight,
            )
        else:
            stream = self.post_attention_residual(
                self.post_attention_norm(branch, out_dtype=stream.dtype), stream
            )
            ffn_in = self.ffn_norm(stream, out_dtype=self.dtype)

        use_fused_ffn = next_norm_weight is not None and can_use_fused_residual_norm(
            ffn_in, self.post_ffn_norm.eps
        )
        if (
            use_fused_ffn
            and isinstance(self.feed_forward, ErgoMoE)
            and self.feed_forward.shared_expert_output_norm.eps
            == self.post_ffn_norm.eps
        ):
            routed_out, shared_sum = self.feed_forward(
                ffn_in,
                sequence_parallel=sequence_parallel,
                num_tokens=num_tokens,
                return_shared_pair=True,
            )
            return fused_residual_norm(
                routed_out,
                stream,
                self.post_ffn_norm.weight,
                self.post_ffn_residual.branch_coeff,
                self.post_ffn_residual.residual_coeff,
                next_norm_weight,
                shared=shared_sum,
                shared_scale=self.feed_forward.shared_expert_output_norm.scale,
            )

        if sequence_parallel:
            assert num_tokens is not None
            if isinstance(self.feed_forward, ErgoMoE):
                branch = self.feed_forward(
                    ffn_in, sequence_parallel=True, num_tokens=num_tokens
                )
            else:
                mlp_in = (
                    all_gather_tokens_fp8_wire(ffn_in, num_tokens)
                    if envs.VLLM_TPU_ERGO_SP_FP8_AG
                    else dense_sequence_parallel.all_gather_tokens(ffn_in, num_tokens)
                )
                mlp_partial = self.feed_forward(
                    mlp_in,
                    reduce_results=False,
                )
                branch = tensor_model_parallel_reduce_scatter(
                    mlp_partial.contiguous(), 0
                )
        else:
            branch = self.feed_forward(ffn_in)

        if use_fused_ffn and can_use_fused_residual_norm(
            branch, self.post_ffn_norm.eps
        ):
            assert next_norm_weight is not None
            return fused_residual_norm(
                branch,
                stream,
                self.post_ffn_norm.weight,
                self.post_ffn_residual.branch_coeff,
                self.post_ffn_residual.residual_coeff,
                next_norm_weight,
            )

        stream = self.post_ffn_residual(
            self.post_ffn_norm(branch, out_dtype=stream.dtype), stream
        )
        if next_norm_weight is not None:
            return stream, None
        return stream


def _all_gather_aux_states(
    aux_hidden_states: list[torch.Tensor],
    num_tokens: int | torch.SymInt,
    out_dtype: torch.dtype | None = None,
) -> list[torch.Tensor]:
    if not aux_hidden_states:
        return []
    casted = (
        [state.to(out_dtype) for state in aux_hidden_states]
        if out_dtype is not None
        else aux_hidden_states
    )
    if len(casted) == 1:
        gathered_one = dense_sequence_parallel.all_gather_tokens(casted[0], num_tokens)
        return [gathered_one.contiguous() if out_dtype is not None else gathered_one]
    hidden_size = casted[0].shape[-1]
    packed = torch.cat(casted, dim=-1)
    gathered = dense_sequence_parallel.all_gather_tokens(packed, num_tokens)
    chunks = gathered.split(hidden_size, dim=-1)
    if out_dtype is not None:
        return [chunk.contiguous() for chunk in chunks]
    return list(chunks)


@support_torch_compile
class ErgoModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        # The compile wrapper keys the on-disk compile cache on self.prefix.
        self.prefix = prefix
        config = cast(ErgoConfig, vllm_config.model_config.hf_config)
        self.residual_dtype = torch.float32
        self.dtype = cast(torch.dtype, vllm_config.model_config.dtype)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.register_buffer(
            "_tp_rank_buf",
            torch.tensor([get_tensor_model_parallel_rank()], dtype=torch.int32),
            persistent=False,
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=self.residual_dtype,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            [
                ErgoDecoderLayer(config, vllm_config, i, f"{prefix}.layers.{i}")
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        if envs.VLLM_TPU_ERGO_SP_FP8_AG:
            prebuild_sp_fp8_ag_ops()
        self._use_fused_residual_norm = (
            fused_residual_norm_enabled()
            and register_fused_residual_norm_ops(config.rms_norm_eps)
        )
        self._first_swa_attn = next(
            (
                layer.attention
                for layer in self.layers
                if layer.attention.rotary_emb is not None
            ),
            None,
        )

    @property
    def aux_hidden_state_dtype(self) -> torch.dtype:
        """Dtype of returned auxiliary hidden states."""
        return self.dtype if envs.VLLM_TPU_ERGO_AUX_STATES_BF16 else self.residual_dtype

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _embed_input_ids_sp_rs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Shard vocab-parallel embedding directly via FP32 reduce-scatter."""
        embed = self.embed_tokens
        si = embed.shard_indices
        masked_input, input_mask = get_masked_input_and_mask(
            input_ids,
            getattr(embed, "org_vocab_start_index", si.org_vocab_start_index),
            getattr(embed, "org_vocab_end_index", si.org_vocab_end_index),
            getattr(embed, "num_org_vocab_padding", si.num_org_vocab_padding),
            getattr(embed, "added_vocab_start_index", si.added_vocab_start_index),
            getattr(embed, "added_vocab_end_index", si.added_vocab_end_index),
        )
        local_emb = embed.quant_method.embedding(embed, masked_input.long())
        local_emb = local_emb.masked_fill(input_mask.unsqueeze(-1), 0)
        return tensor_model_parallel_reduce_scatter(local_emb.contiguous(), 0).to(
            self.residual_dtype
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            assert input_ids is not None
            num_tokens: int | torch.SymInt = input_ids.shape[0]
        else:
            num_tokens = inputs_embeds.shape[0]
        sp = self.tp_size > 1 and _use_ergo_sequence_parallel(num_tokens, self.tp_size)
        embed = self.embed_tokens
        use_embed_rs = (
            sp
            and envs.VLLM_TPU_ERGO_SP_EMBED_RS
            and inputs_embeds is None
            and getattr(embed, "tp_size", self.tp_size) > 1
            and getattr(embed, "reduce_results", True)
            and getattr(embed, "parallel_group", None) is None
            and not getattr(embed, "use_fused_embedding", False)
            and not getattr(embed, "_tpu_dp_vocab", False)
        )
        tp_rank_buf = cast(torch.Tensor, self._tp_rank_buf)
        if use_embed_rs:
            assert input_ids is not None
            x = self._embed_input_ids_sp_rs(input_ids)
            # Keep _tp_rank_buf lifted right after embed_tokens across SP/non-SP traces.
            x = x + (tp_rank_buf.to(self.residual_dtype) * 0.0)
        else:
            if inputs_embeds is None:
                assert input_ids is not None
                x = self.embed_input_ids(input_ids)
            else:
                x = inputs_embeds
            x = x.to(self.residual_dtype)
            if self.tp_size > 1:
                x = (
                    dense_sequence_parallel.slice_token_shard(
                        x, num_tokens, tp_rank_buf, self.tp_size
                    )
                    if sp
                    else dense_sequence_parallel.replicated_tokens(
                        x, num_tokens, tp_rank_buf
                    )
                )
        aux_hidden_states: list[torch.Tensor] = []
        if 0 in self.aux_hidden_state_layers:
            aux_hidden_states.append(x)
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
        first_swa = self._first_swa_attn
        if (
            first_swa is not None
            and first_swa.__dict__.get("_attn_op_instance") is not None
            and first_swa.rotary_emb is not None
        ):
            swa_handle = first_swa.__dict__["_attn_op_instance"]
            rope_cos_sin = precompute_interleaved_rope_cos_sin_128(
                first_swa.rotary_emb,
                positions,
                torch_mod=swa_handle.torch_mod,
                eval_spec_cos_sin=swa_handle.eval_spec_cos_sin,
            )
        if self._use_fused_residual_norm and len(self.layers) > 0:
            attn_in: torch.Tensor | None = self.layers[0].attention_norm(
                x, out_dtype=self.dtype
            )
            num_layers = len(self.layers)
            for layer_idx, layer in enumerate(self.layers):
                next_w = (
                    self.layers[layer_idx + 1].attention_norm.weight
                    if layer_idx + 1 < num_layers
                    else self.norm.weight
                )
                x, attn_in = layer(
                    positions,
                    x,
                    sequence_parallel=sp,
                    num_tokens=num_tokens,
                    attn_in=attn_in,
                    next_norm_weight=next_w,
                    rope_cos_sin=rope_cos_sin,
                )
                if layer_idx + 1 in self.aux_hidden_state_layers:
                    aux_hidden_states.append(x)
            out = attn_in if attn_in is not None else self.norm(x, out_dtype=self.dtype)
        else:
            for layer_idx, layer in enumerate(self.layers):
                x = layer(
                    positions,
                    x,
                    sequence_parallel=sp,
                    num_tokens=num_tokens,
                    rope_cos_sin=rope_cos_sin,
                )
                if layer_idx + 1 in self.aux_hidden_state_layers:
                    aux_hidden_states.append(x)
            out = self.norm(x, out_dtype=self.dtype)
        aux_out_dtype = self.dtype if envs.VLLM_TPU_ERGO_AUX_STATES_BF16 else None
        if sp:
            out = dense_sequence_parallel.all_gather_tokens(out, num_tokens)
            aux_hidden_states = _all_gather_aux_states(
                aux_hidden_states, num_tokens, out_dtype=aux_out_dtype
            )
        elif aux_out_dtype is not None and aux_hidden_states:
            aux_hidden_states = [
                state.to(aux_out_dtype).contiguous() for state in aux_hidden_states
            ]
        if self.aux_hidden_state_layers:
            return out, aux_hidden_states
        return out


class ErgoForCausalLM(nn.Module):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".router_bias": ".gate.e_score_correction_bias",
            ".shared_up_proj": ".shared_up_proj.weight",
            ".shared_down_proj": ".shared_down_proj.weight",
            ".feed_forward.up_proj": ".feed_forward.experts.up_proj",
            ".feed_forward.down_proj": ".feed_forward.experts.down_proj",
            ".feed_forward.up_proj_scale": ".feed_forward.experts.up_proj_scale",
            ".feed_forward.down_proj_scale": ".feed_forward.experts.down_proj_scale",
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.config = config = cast(ErgoConfig, vllm_config.model_config.hf_config)
        parallel = vllm_config.parallel_config
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.enable_eplb
        ):
            raise NotImplementedError(
                "Ergo TPU supports TP, DP attention and EP; "
                "PP, context parallelism and EPLB are not supported"
            )
        use_ep = parallel.enable_expert_parallel
        tp_size = get_tensor_model_parallel_world_size()
        if (tp_size > 1 or parallel.data_parallel_size > 1) and not use_ep:
            raise NotImplementedError(
                "Ergo TPU shards its routed experts by expert parallelism only; "
                "pass --enable-expert-parallel with TP or DP"
            )
        if use_ep and parallel.expert_placement_strategy != "linear":
            raise NotImplementedError("Ergo EP requires linear expert placement")
        if use_ep and config.num_experts % (tp_size * parallel.data_parallel_size):
            raise ValueError("Ergo expert count must be divisible by TP * DP")
        if config.tie_word_embeddings:
            raise NotImplementedError("Ergo TPU expects an untied output projection")
        if config.moe_routing_method != "sigmoid_topk":
            raise NotImplementedError(
                "Ergo TPU routes with sigmoid_topk, got "
                f"moe_routing_method={config.moe_routing_method!r}"
            )
        if not config.moe_expert_output_rms_norm or config.moe_latent_size:
            raise NotImplementedError(
                "Ergo TPU expects per-expert output norms and no latent MoE "
                "projection (moe_expert_output_rms_norm=true, moe_latent_size=0)"
            )
        quant = vllm_config.model_config.quantization
        if quant not in (None, "mxfp4"):
            raise NotImplementedError(
                "Ergo TPU serves the BF16 and MXFP4 checkpoints only, got "
                f"quantization={quant}"
            )
        placement = load_ergo_ep_placement()
        if placement is not None:
            expected_moe_layers = config.num_hidden_layers - config.num_dense_blocks
            if placement.num_moe_layers != expected_moe_layers:
                raise ValueError(
                    f"Ergo EP placement expects {placement.num_moe_layers} MoE "
                    f"layers, model has {expected_moe_layers}"
                )
            if placement.num_experts != config.num_experts:
                raise ValueError(
                    f"Ergo EP placement expects {placement.num_experts} experts, "
                    f"model has {config.num_experts}"
                )
            ep_size = tp_size * parallel.data_parallel_size if use_ep else 1
            if (
                use_ep
                and placement.ep_size is not None
                and placement.ep_size != ep_size
            ):
                raise ValueError(
                    f"Ergo EP placement expects ep_size={placement.ep_size}, "
                    f"got {ep_size}"
                )
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        self._layer_expert_orders: dict[int, tuple[int, ...]] = {
            layer_idx: layer.feed_forward.experts.local_expert_order
            for layer_idx, layer in enumerate(self.model.layers)
            if isinstance(layer.feed_forward, ErgoMoE)
            and layer.feed_forward.experts.local_expert_order is not None
        }
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}lm_head"
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @property
    def aux_hidden_state_dtype(self) -> torch.dtype:
        """Dtype of returned auxiliary hidden states for DSpark KV warmup."""
        return self.model.aux_hidden_state_dtype

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Tag layers whose post-layer state feeds an eagle/DSpark draft."""
        invalid = [i for i in layers if i < 0 or i > len(self.model.layers)]
        if invalid:
            raise ValueError(f"Invalid Ergo aux hidden-state layers: {invalid}")
        self.model.aux_hidden_state_layers = tuple(layers)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return None if logits is None else logits.float()

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return this TP rank's vocab shard of the logits, without the gather.

        Unlike ``compute_logits`` the result is ``(tokens, vocab // tp)`` for the
        local shard only. The sharded-verify runner uses the presence of this
        method only to discover the model; it does not call it for logits.
        """
        logits = self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
        return logits.float()

    @staticmethod
    def is_stacked_expert_weight(name: str) -> bool:
        """Whether checkpoint tensor ``name`` stacks one row per routed expert,
        so that an EP rank needs only its own rows of it."""
        return name.endswith(_STACKED_EXPERT_SUFFIXES)

    def stacked_expert_row_order(self, name: str) -> tuple[int, ...] | None:
        """Return slot-ordered global expert ids for stacked tensor ``name``."""
        if not self._layer_expert_orders or not self.is_stacked_expert_weight(name):
            return None
        match = _STACKED_LAYER_RE.search(name)
        if match is None:
            return None
        return self._layer_expert_orders.get(int(match.group(1)))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def vllm_layout(weights: Iterable[tuple[str, torch.Tensor]]):
            for name, tensor in weights:
                if name.endswith(_IN_OUT_SUFFIXES):
                    tensor = tensor.t()
                yield name, tensor

        loader = AutoWeightsLoader(self)
        return loader.load_weights(vllm_layout(weights), mapper=self.hf_to_vllm_mapper)
