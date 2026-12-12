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
"""Inkling text decoder on TPU (InklingForConditionalGeneration checkpoints).

Follows transformers' ``modeling_inkling.py`` numerics. Per layer:

    h = h + attn_sconv(attention(attn_norm(h)))
    h = h + mlp_sconv(mlp(mlp_norm(h)))

with no RoPE: positions enter through a relative position bias, the short
convolutions ``y = x + conv(x)`` (k, v and both sublayer outputs) and, on
the global layers, a log scaling of q and of the bias. q and k are
RMS-normalized per head (scale ``1 / head_dim``). Sliding layers attend over
a 512-token window with a 512-token bias, global layers over the whole context
with a 1024-token bias. Layers below ``dense_mlp_idx`` run a dense SwiGLU,
the rest a sigmoid-routed MoE whose two shared experts share the routing
softmax with the top-k routed ones. The logits are
``unembed(norm(h) / logits_mup_width_multiplier)`` over the unpadded vocab.

Attention runs ``ops.attention`` over the KV cache of a stock ``Attention``
layer, which only owns that cache; the conv states live in one
``InklingConvState`` per layer. Vision, audio and MTP weights are skipped.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.utils import extract_layer_index, maybe_prefix
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.inkling.configs import InklingModelConfig
from vllm.v1.attention.backend import AttentionType

from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedConfig,
)
from vllm_torchtpu.layers.adapter.router_topk import rowmax_select
from vllm_torchtpu.models.inkling.config import cache_kv_heads, local_kv_heads
from vllm_torchtpu.models.inkling.conv_state import (
    ConvStream,
    InklingConvState,
    conv_state_shape,
    runtime_metadata,
)
from vllm_torchtpu.models.inkling.ops import attention
from vllm_torchtpu.models.inkling.ops.matmul import fp32_accumulate_matmul_nt
from vllm_torchtpu.models.inkling.quant import (
    experts_excluded,
    load_routed_expert_tensor,
)

WeightLoader = Callable[[torch.Tensor, torch.Tensor], None]


def _config(vllm_config: VllmConfig) -> InklingModelConfig:
    config = vllm_config.model_config.hf_text_config
    if not isinstance(config, InklingModelConfig):
        raise TypeError(
            f"Inkling needs vLLM's InklingModelConfig (model_type "
            f"inkling_mm_model); got {type(config).__qualname__}."
        )
    return config


def _bf16_config(vllm_config: VllmConfig) -> VllmUnquantizedConfig:
    """The TPU bf16 methods for every layer but the routed experts (the
    checkpoint quantizes nothing else)."""
    quant_config = vllm_config.quant_config
    if isinstance(quant_config, VllmUnquantizedConfig):
        return quant_config
    VllmUnquantizedConfig.set_configs(vllm_config)
    return VllmUnquantizedConfig()


def kv_channels(config: InklingModelConfig, tp_size: int) -> int:
    """Per-rank K/V width of the conv-state pool: the wider layer kind."""
    return max(
        local_kv_heads(config.swa_num_key_value_heads, tp_size) * config.swa_head_dim,
        local_kv_heads(config.num_key_value_heads, tp_size) * config.head_dim,
    )


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """transformers' InklingRMSNorm: normalized in fp32, rounded to
    ``x.dtype``, then times the weight."""
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)
    return weight * normed


def inkling_route(
    logits: torch.Tensor,
    bias: torch.Tensor,
    top_k: int,
    scale: torch.Tensor | float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """transformers' InklingTopkRouter on fp32 ``logits [T, R + S]``.

    Picks the top-k routed experts by ``sigmoid(logit) + bias`` (``bias [R]``)
    and weighs them with the S shared experts by ``softmax(logsigmoid(.))``
    over those k + S logits, times ``scale``. Returns the routed weights
    ``[T, k]`` and ids (int32), and the shared weights ``[T, S]``; weights in
    ``out_dtype``.
    """
    num_routed = bias.shape[0]
    routed, shared = logits[:, :num_routed], logits[:, num_routed:]
    # Sort-free top-k (the Pallas router kernel on TPU).
    _, ids = rowmax_select(torch.sigmoid(routed) + bias, top_k)
    picked = torch.cat([routed.gather(1, ids.long()), shared], dim=-1)
    weights = (torch.softmax(F.logsigmoid(picked), dim=-1) * scale).to(out_dtype)
    return weights[:, :top_k], ids.to(torch.int32), weights[:, top_k:]


def head_shard_loader(
    total_heads: int, dim: int = 0, transform: WeightLoader | None = None
) -> WeightLoader:
    """Loads this rank's heads of a tensor whose ``dim`` is ``total_heads``
    equal blocks. Under TP above the head count each head is replicated over
    ``tp / total_heads`` consecutive ranks, as QKVParallelLinear does."""

    def load(param: torch.Tensor, loaded: torch.Tensor) -> None:
        tp_size = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        local = local_kv_heads(total_heads, tp_size)
        first = (
            rank * local if total_heads >= tp_size else rank // (tp_size // total_heads)
        )
        per_head = loaded.shape[dim] // total_heads
        shard = loaded.narrow(dim, first * per_head, local * per_head)
        (transform or default_weight_loader)(param, shard)

    return load


def _load_conv_taps(param: torch.Tensor, conv_weight: torch.Tensor) -> None:
    """Depthwise Conv1d weight ``[C, 1, K]`` (last tap on the current token)
    -> fp32 taps ``[K, C]`` indexed by lag."""
    default_weight_loader(param, conv_weight[:, 0, :].flip(-1).t().float())


def _parameter(
    shape: tuple[int, ...], dtype: torch.dtype, loader: WeightLoader | None = None
) -> nn.Parameter:
    param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    if loader is not None:
        set_weight_attrs(param, {"weight_loader": loader})
    return param


def _load_interleaved_gate_up(layer: MergedColumnParallelLinear) -> WeightLoader:
    """``[..., 2I, H]`` with gate/up rows interleaved (row 2j gate j, 2j + 1
    up j), stacked over leading experts, into a merged [gate; up] linear."""

    def load(param: torch.Tensor, loaded: torch.Tensor) -> None:
        hidden = loaded.shape[-1]
        for shard_id, rows in enumerate((slice(0, None, 2), slice(1, None, 2))):
            part = loaded[..., rows, :].reshape(-1, hidden)
            layer.weight_loader(param, part, shard_id)

    return load


class InklingRMSNorm(nn.Module):
    """Holds an RMSNorm weight; ``rms_norm`` applies it."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = _parameter((hidden_size,), dtype)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


class InklingAttention(nn.Module):
    """Relative-bias attention with per-head q/k RMSNorm and short convs on
    k and v; global layers also log-scale q and the bias."""

    def __init__(
        self, vllm_config: VllmConfig, conv_state: InklingConvState, prefix: str
    ) -> None:
        super().__init__()
        config = _config(vllm_config)
        layer_id = extract_layer_index(prefix)
        bf16 = _bf16_config(vllm_config)
        dtype = vllm_config.model_config.dtype
        self.is_local = layer_id in config.local_layer_ids
        if self.is_local:
            num_heads = config.swa_num_attention_heads
            num_kv_heads = config.swa_num_key_value_heads
            self.head_dim = config.swa_head_dim
            self.window: int | None = config.sliding_window_size
            rel_extent = config.sliding_window_size
            self.log_scaling = None
        else:
            num_heads = config.num_attention_heads
            num_kv_heads = config.num_key_value_heads
            self.head_dim = config.head_dim
            self.window = None
            rel_extent = config.rel_extent
            self.log_scaling = (
                None
                if config.log_scaling_n_floor is None
                else (float(config.log_scaling_n_floor), config.log_scaling_alpha)
            )
        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = local_kv_heads(num_kv_heads, tp_size)
        # Both kinds share one KV page layout; see cache_kv_heads.
        self.kv_repeat = cache_kv_heads(config, tp_size) // self.num_kv_heads
        self.d_rel = config.d_rel
        self.eps = config.rms_norm_eps
        # q and k are RMS-normalized per head, hence 1/d rather than 1/sqrt(d).
        self.scale = 1.0 / self.head_dim
        self.conv_state = conv_state
        hidden = config.hidden_size

        def column(output_size: int, name: str) -> ColumnParallelLinear:
            return ColumnParallelLinear(
                hidden,
                output_size,
                bias=False,
                quant_config=bf16,
                prefix=f"{prefix}.{name}",
            )

        def kv_linear(name: str) -> ReplicatedLinear:
            """A projection onto this rank's KV heads (replicated past TP)."""
            layer = ReplicatedLinear(
                hidden,
                self.num_kv_heads * self.head_dim,
                bias=False,
                quant_config=bf16,
                prefix=f"{prefix}.{name}",
            )
            # pyrefly: ignore[missing-attribute]
            layer.weight.weight_loader = head_shard_loader(num_kv_heads)
            return layer

        self.wq_du = column(num_heads * self.head_dim, "wq_du")
        self.wr_du = column(num_heads * self.d_rel, "wr_du")
        self.wk_dv = kv_linear("wk_dv")
        self.wv_dv = kv_linear("wv_dv")
        self.wo_ud = RowParallelLinear(
            num_heads * self.head_dim,
            hidden,
            bias=False,
            quant_config=bf16,
            prefix=f"{prefix}.wo_ud",
        )
        self.q_norm = InklingRMSNorm(self.head_dim, self.eps, dtype)
        self.k_norm = InklingRMSNorm(self.head_dim, self.eps, dtype)
        self.rel_proj = _parameter((self.d_rel, rel_extent), dtype)
        taps_loader = head_shard_loader(num_kv_heads, transform=_load_conv_taps)
        taps_shape = (config.sconv_kernel_size, self.num_kv_heads * self.head_dim)
        self.k_taps = _parameter(taps_shape, torch.float32, taps_loader)
        self.v_taps = _parameter(taps_shape, torch.float32, taps_loader)
        # Owns this layer's paged KV cache and its spec (sliding window or
        # full); never called, ops.attention reads and writes the cache.
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scale=self.scale,
            num_kv_heads=self.num_kv_heads * self.kv_repeat,
            cache_config=vllm_config.cache_config,
            per_layer_sliding_window=self.window,
            attn_type=AttentionType.DECODER,
            prefix=f"{prefix}.attn",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_tokens = x.shape[0]
        q, _ = self.wq_du(x)
        q = self.q_norm(q.view(num_tokens, self.num_heads, self.head_dim))
        k, _ = self.wk_dv(x)
        k = self.conv_state.conv(k, self.k_taps, ConvStream.KEY)
        k = self.k_norm(k.view(num_tokens, self.num_kv_heads, self.head_dim))
        v, _ = self.wv_dv(x)
        v = self.conv_state.conv(v, self.v_taps, ConvStream.VALUE)
        v = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)
        rel, _ = self.wr_du(x)
        rel = rel.view(num_tokens, self.num_heads, self.d_rel)
        out = self._attend(q, k, v, rel)
        out, _ = self.wo_ud(out.reshape(num_tokens, -1))
        return out

    def _attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel: torch.Tensor
    ) -> torch.Tensor:
        kv_cache = self.attn.kv_cache
        metadata = runtime_metadata(self.attn.layer_name)
        if metadata is None or kv_cache.numel() == 0:
            # Profile run: no KV cache yet.
            return torch.zeros_like(q)
        return attention.inkling_attention(
            q,
            k,
            v,
            rel,
            self.rel_proj,
            kv_cache,
            block_tables=metadata.block_tables,
            seq_lens=metadata.seq_lens,
            query_start_loc=metadata.query_start_loc,
            request_distribution=metadata.request_distribution,
            sm_scale=self.scale,
            sliding_window=self.window,
            log_scaling=self.log_scaling,
        )


class InklingDenseMLP(nn.Module):
    """SwiGLU ``w2_md(silu(gate) * up) * global_scale`` (layers below
    ``dense_mlp_idx``)."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _config(vllm_config)
        bf16 = _bf16_config(vllm_config)
        inter = config.dense_intermediate_size
        self.w13_dn = MergedColumnParallelLinear(
            config.hidden_size,
            [inter, inter],
            bias=False,
            quant_config=bf16,
            prefix=f"{prefix}.w13_dn",
        )
        # pyrefly: ignore[missing-attribute]
        self.w13_dn.weight.weight_loader = _load_interleaved_gate_up(self.w13_dn)
        self.w2_md = RowParallelLinear(
            inter,
            config.hidden_size,
            bias=False,
            quant_config=bf16,
            prefix=f"{prefix}.w2_md",
        )
        self.global_scale = _parameter((1,), vllm_config.model_config.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.w13_dn(x)
        gate, up = gate_up.chunk(2, dim=-1)
        out, _ = self.w2_md(F.silu(gate) * up)
        return out * self.global_scale


class InklingGate(nn.Module):
    """The router's parameters, under the checkpoint's names: ``weight``
    ``[R + S, H]``, the choice-only ``bias`` ``[R]`` and ``global_scale``."""

    def __init__(self, config: InklingModelConfig, dtype: torch.dtype) -> None:
        super().__init__()
        num_experts = config.n_routed_experts + config.n_shared_experts
        self.weight = _parameter((num_experts, config.hidden_size), dtype)
        self.bias = _parameter((config.n_routed_experts,), torch.float32)
        self.global_scale = _parameter((1,), torch.float32)


class InklingSharedExperts(nn.Module):
    """The S shared ("sink") SwiGLU experts as one TP-sharded MLP whose
    intermediate columns are scaled by their expert's routing weight; the
    down projection sums the experts and leaves a TP-partial result."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _config(vllm_config)
        bf16 = _bf16_config(vllm_config)
        total = config.n_shared_experts * config.intermediate_size
        self.shared_w13 = MergedColumnParallelLinear(
            config.hidden_size,
            [total, total],
            bias=False,
            quant_config=bf16,
            prefix=f"{prefix}.shared_w13",
        )
        # pyrefly: ignore[missing-attribute]
        self.shared_w13.weight.weight_loader = _load_interleaved_gate_up(
            self.shared_w13
        )
        self.shared_w2 = RowParallelLinear(
            total,
            config.hidden_size,
            bias=False,
            quant_config=bf16,
            reduce_results=False,
            prefix=f"{prefix}.shared_w2",
        )
        # pyrefly: ignore[missing-attribute]
        self.shared_w2.weight.weight_loader = self._load_w2
        local = self.shared_w2.input_size_per_partition
        first = get_tensor_model_parallel_rank() * local
        self.register_buffer(
            "column_expert",
            torch.arange(first, first + local) // config.intermediate_size,
            persistent=False,
        )

    def _load_w2(self, param: torch.Tensor, loaded: torch.Tensor) -> None:
        """``[S, H, I]`` -> ``[H, S * I]`` (expert-major columns)."""
        stacked = loaded.permute(1, 0, 2).reshape(loaded.shape[1], -1)
        self.shared_w2.weight_loader(param, stacked)

    def forward(self, x: torch.Tensor, gammas: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.shared_w13(x)
        gate, up = gate_up.chunk(2, dim=-1)
        act = F.silu(gate) * up * gammas[:, self.column_expert]
        out, _ = self.shared_w2(act)
        return out


class InklingMoE(nn.Module):
    """Sigmoid-routed top-k experts plus S shared experts that join the
    routing softmax (``inkling_route``); routed experts NVFP4 or bf16."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _config(vllm_config)
        if not (
            config.n_shared_experts
            and config.shared_expert_sink
            and config.use_gate_bias
            and config.use_global_scale
            and config.gate_activation == "sigmoid"
            and config.norm_after_topk
        ):
            raise NotImplementedError(
                "Inkling on TPU supports the released router: sigmoid gate with "
                "a bias and global scale, shared sink experts, renormalized "
                "after top-k."
            )
        dtype = vllm_config.model_config.dtype
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.gate = InklingGate(config, dtype)
        layer_id = extract_layer_index(prefix)
        quant_config: QuantizationConfig | None = vllm_config.quant_config
        exclude = getattr(quant_config, "exclude_modules", None) or ()
        if quant_config is None or experts_excluded(exclude, layer_id):
            quant_config = _bf16_config(vllm_config)
        self.experts = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=self.top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            renormalize=False,
            quant_config=quant_config,
            custom_routing_function=self._route,
            router_logits_dtype=torch.float32,
            activation="silu",
            # One all-reduce of routed + shared in forward().
            reduce_results=False,
            prefix=f"{prefix}.experts",
        )
        # Also under TPU_USE_ROUTING_MOE, whose kernel would otherwise reduce.
        self.experts.moe_config.skip_final_all_reduce = True
        self.shared_experts = InklingSharedExperts(
            vllm_config, f"{prefix}.shared_experts"
        )

    def _scale(self) -> torch.Tensor:
        return self.gate.global_scale * self.route_scale

    def _route(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FusedMoE ``custom_routing_function``: the routed part of
        ``inkling_route`` of the gate logits."""
        del renormalize
        weights, ids, _ = inkling_route(
            gating_output, self.gate.bias, topk, self._scale(), hidden_states.dtype
        )
        return weights, ids

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = fp32_accumulate_matmul_nt(x, self.gate.weight)
        _, _, gammas = inkling_route(
            logits, self.gate.bias, self.top_k, self._scale(), x.dtype
        )
        routed = self.experts(hidden_states=x, router_logits=logits)
        out = routed + self.shared_experts(x, gammas)
        return tensor_model_parallel_all_reduce(out)


class InklingDecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _config(vllm_config)
        layer_id = extract_layer_index(prefix)
        dtype = vllm_config.model_config.dtype
        hidden, eps = config.hidden_size, config.rms_norm_eps
        tp_size = get_tensor_model_parallel_world_size()
        self.conv_state = InklingConvState(
            vllm_config,
            f"{prefix}.conv_state",
            kv_channels=kv_channels(config, tp_size),
            hidden_size=hidden,
            kernel_size=config.sconv_kernel_size,
        )
        self.attn_norm = InklingRMSNorm(hidden, eps, dtype)
        self.attn = InklingAttention(vllm_config, self.conv_state, f"{prefix}.attn")
        self.mlp_norm = InklingRMSNorm(hidden, eps, dtype)
        self.mlp: nn.Module = (
            InklingDenseMLP(vllm_config, f"{prefix}.mlp")
            if layer_id < config.dense_mlp_idx
            else InklingMoE(vllm_config, f"{prefix}.mlp")
        )
        taps_shape = (config.sconv_kernel_size, hidden)
        self.attn_taps = _parameter(taps_shape, torch.float32, _load_conv_taps)
        self.mlp_taps = _parameter(taps_shape, torch.float32, _load_conv_taps)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        a = self.attn(self.attn_norm(h))
        h = h + self.conv_state.conv(a, self.attn_taps, ConvStream.ATTN_OUT)
        m = self.mlp(self.mlp_norm(h))
        return h + self.conv_state.conv(m, self.mlp_taps, ConvStream.MLP_OUT)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class InklingModel(nn.Module):
    """The decoder stack; returns the final-normed hidden states."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _config(vllm_config)
        if not (config.use_embed_norm and config.use_sconv):
            raise NotImplementedError(
                "Inkling on TPU supports the released layout: embedding norm "
                "and short convolutions."
            )
        # Keys the compile cache directory (see
        # _patch_vllm_compile_prefix_isolation).
        self.prefix = prefix
        self.config = config
        dtype = vllm_config.model_config.dtype
        self.embed = VocabParallelEmbedding(
            config.padded_vocab_size,
            config.hidden_size,
            quant_config=_bf16_config(vllm_config),
            prefix=f"{prefix}.embed",
        )
        self.embed_norm = InklingRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.layers = nn.ModuleList(
            InklingDecoderLayer(vllm_config, prefix=f"{prefix}.layers.{idx}")
            for idx in range(config.num_hidden_layers)
        )
        self.norm = InklingRMSNorm(config.hidden_size, config.rms_norm_eps, dtype)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed(input_ids))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # The ops derive positions from the attention metadata.
        del positions
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class InklingLMHeadMethod(UnquantizedEmbeddingMethod):
    """The bf16 unembedding with fp32 logits (the fp32 accumulator)."""

    def apply(
        self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        assert bias is None, "Inkling's unembedding has no bias"
        return fp32_accumulate_matmul_nt(x, cast(torch.Tensor, layer.weight))


class InklingForConditionalGeneration(nn.Module, HasInnerState, IsHybrid):
    """Inkling text model; the checkpoint's vision and audio towers and MTP
    head are not served."""

    # Checkpoint name pieces -> parameter name pieces, applied in order.
    _renames = (
        ("model.llm.unembed.", "lm_head."),
        ("model.llm.", "model."),
        (".attn.rel_logits_proj.proj", ".attn.rel_proj"),
        (".attn.k_sconv.weight", ".attn.k_taps"),
        (".attn.v_sconv.weight", ".attn.v_taps"),
        (".attn_sconv.weight", ".attn_taps"),
        (".mlp_sconv.weight", ".mlp_taps"),
        (".shared_experts.shared_w13_weight", ".shared_experts.shared_w13.weight"),
        (".shared_experts.shared_w2_weight", ".shared_experts.shared_w2.weight"),
    )
    _skipped_prefixes = ("model.visual.", "model.audio.", "model.mtp.")
    _routed_expert = re.compile(r"^(model\.layers\.\d+\.mlp)\.experts\.(.+)$")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _config(vllm_config)
        self.config = config
        self.model = InklingModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.padded_vocab_size,
            config.hidden_size,
            quant_config=_bf16_config(vllm_config),
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.lm_head.quant_method = InklingLMHeadMethod()
        self.logits_divisor = config.logits_mup_width_multiplier or 1.0
        # Drops the padded vocabulary rows after the gather.
        self.logits_processor = LogitsProcessor(
            config.padded_vocab_size,
            org_vocab_size=config.vocab_size,
            soft_cap=config.final_logit_softcapping,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        assert intermediate_tensors is None, "TPUInklingConfig rejects PP"
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        # muP: transformers divides the bf16 final hidden states.
        return self.logits_processor(self.lm_head, hidden_states / self.logits_divisor)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        config = _config(vllm_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        return (
            conv_state_shape(
                kv_channels=kv_channels(config, tp_size),
                hidden_size=config.hidden_size,
                kernel_size=config.sconv_kernel_size,
            ),
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype]:
        return (vllm_config.model_config.dtype,)

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.short_conv_state_copy_func()

    def checkpoint_name_to_param(self, name: str) -> str | None:
        """The parameter a checkpoint tensor loads into; None for tensors the
        text model does not serve (towers, MTP, layers past
        ``num_hidden_layers``)."""
        if name.startswith(self._skipped_prefixes):
            return None
        for old, new in self._renames:
            name = name.replace(old, new)
        match = re.match(r"^model\.layers\.(\d+)\.", name)
        if match is not None and int(match.group(1)) >= self.config.num_hidden_layers:
            return None
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        modules = dict(self.named_modules())
        loaded: set[str] = set()
        for checkpoint_name, weight in weights:
            name = self.checkpoint_name_to_param(checkpoint_name)
            if name is None:
                continue
            if (match := self._routed_expert.match(name)) is not None:
                mlp, key = match.groups()
                experts = cast(InklingMoE, modules[mlp]).experts.routed_experts
                for param in load_routed_expert_tensor(experts, key, weight):
                    loaded.add(f"{mlp}.experts.routed_experts.{param}")
                continue
            if name not in params:
                raise ValueError(
                    f"Unexpected Inkling checkpoint tensor: {checkpoint_name}"
                )
            param = params[name]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
            loaded.add(name)
        if missing := params.keys() - loaded:
            raise ValueError(f"Missing Inkling checkpoint tensors: {sorted(missing)}")
        return loaded
