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
"""Inkling2LoopForConditionalGeneration: thinkingmachines/Inkling-2-Mini.

Follows transformers' ``modeling_inkling2_loop.py`` numerics (non-loop
pieces: ``modeling_inkling2.py``). Per decoder layer ``i``:

    in    = h                          if i == 0
          = attn_res(blocks, h)        else (1 query; 3 on global layers:
                                             separate q / k / v inputs)
    a     = attn_sconv(attention(norm(in)))
    if i % n_layers_per_attn_res_block == 0:  blocks += [h]; partial = a
    else:                                      partial = h + a
    h'    = partial + mlp_sconv(moe(mlp_norm(attn_res(blocks, partial))))

with no RoPE: positions enter through a relative position bias, the short
convolutions of k, v and both sublayer outputs, and (global layers only) a
log scaling of q and of the relative states.

The loop: the core layers ``[core_start, core_end)`` run ``num_passes``
times with shared weights. Every pass restarts from the prelude's ``(h,
blocks)``; pass ``p >= 1`` gates the attention (q, k, v) and MoE inputs of
each core layer with messages read from the previous pass (its blocks past
the first core block, and its last hidden state). Each layer visit (48 for
Mini) owns its KV cache and conv states (``Inkling2VisitCaches``), named by
the visit index so vLLM binds one cache per visit.

Attention runs the ``ops.attention`` XLA reference over the KV cache of a
stock ``Attention`` layer, which only owns that cache. Vision tower and MTP
weights are skipped.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Sequence
from typing import cast

import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.model_executor.models.utils import maybe_prefix
from vllm.model_executor.utils import set_weight_attrs
from vllm.v1.attention.backend import AttentionType

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.env_override import libtpu_flag_value

from . import variants  # noqa: F401  (the supported variants)
from .conv_state import (
    ConvStream,
    Inkling2ConvState,
    conv_state_shape,
    runtime_metadata,
)
from .hf_config import Inkling2LoopTextConfig
from .kernels import attn_res_mix
from .ops import attention, attn_res
from .ops.all_reduce import Inkling2AllReduce
from .ops.lm_head import Inkling2LMHeadMethod, fp32_accumulate_matmul_nt
from .ops.sconv import ConvPlanes

WeightLoader = Callable[[torch.Tensor, torch.Tensor], None]
# The message gates of a core layer, in message order (checkpoint names:
# controllers.{attn,k,v,mlp}).
MESSAGE_KINDS = ("q", "k", "v", "mlp")


def _config(vllm_config: VllmConfig) -> Inkling2LoopTextConfig:
    config = vllm_config.model_config.hf_text_config
    if not isinstance(config, Inkling2LoopTextConfig):
        raise TypeError(
            f"Inkling2 loop models need the TPU Inkling2LoopTextConfig; got "
            f"{type(config).__qualname__} (see register_inkling2_loop_hf_config)."
        )
    return config


# Steps of at least this many (padded) tokens carry the hidden state in two row
# halves; every layer runs everything but its attention core per half, each
# half's attention output and MoE output with its own all-reduce, so one
# half's all-reduce runs while the other half computes. That needs the libtpu
# flags to offload a half's all-reduce, bf16 [4096, 2304] (18.9 MB), to the
# SparseCore and to keep the halves' all-reduces apart (XLA otherwise merges
# them into one that waits for both halves), so without those flags the step
# runs whole.
ROW_HALVES_MIN_TOKENS = 8192


def row_halves_allowed(hidden_size: int, dtype: torch.dtype) -> bool:
    """Whether big steps run in row halves: a TP step whose
    ``LIBTPU_INIT_ARGS`` offload a half's all-reduce to the SparseCore and
    keep independent offloaded all-reduces apart (one operand each)."""
    threshold = libtpu_flag_value(
        "--xla_tpu_sparse_core_all_reduce_offload_min_size_in_bytes"
    )
    half_bytes = ROW_HALVES_MIN_TOKENS // 2 * hidden_size * dtype.itemsize
    return (
        get_tensor_model_parallel_world_size() > 1
        and threshold is not None
        and int(threshold) <= half_bytes
        and libtpu_flag_value(
            "--xla_tpu_sparse_core_all_reduce_offload_max_num_operands"
        )
        == "1"
    )


def _big_step(num_tokens: int | torch.SymInt) -> bool:
    """Whether a step of ``num_tokens`` (padded) runs in row halves when the
    flags allow it: big enough, and halves the layer-input kernel takes."""
    return (
        shape_variants.can_branch_on_token_count()
        and num_tokens >= ROW_HALVES_MIN_TOKENS
        and attn_res_mix.row_parts_fit(num_tokens, 2)
    )


def _local_kv_heads(config: Inkling2LoopTextConfig) -> int:
    return max(1, config.num_key_value_heads // get_tensor_model_parallel_world_size())


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """transformers' Inkling2 (un)weighted RMSNorm: fp32 throughout, the
    weight applied before the cast."""
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        x = x * weight.float()
    return x.to(out_dtype)


def l2_clip(
    x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Scales each head vector (of ``x * scale``) down to L2 norm
    ``threshold``; fp32."""
    x = x.float()
    if scale is not None:
        x = x * scale.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def log_scaling_tau(
    positions: torch.Tensor, n_floor: int, alpha: float
) -> torch.Tensor:
    """``1 + alpha * log(max((position + 1) / n_floor, 1))``, fp32 ``[T]``."""
    return 1.0 + alpha * torch.log(((positions + 1).float() / n_floor).clamp(min=1.0))


def head_shard_loader(
    total_heads: int, dim: int = 0, transform: WeightLoader | None = None
) -> WeightLoader:
    """Loads this rank's heads of a tensor whose ``dim`` is ``total_heads``
    equal blocks. Under TP above the head count each head is replicated over
    ``tp / total_heads`` consecutive ranks, as QKVParallelLinear does."""

    def load(param: torch.Tensor, loaded: torch.Tensor) -> None:
        tp_size = get_tensor_model_parallel_world_size()
        rank = get_tensor_model_parallel_rank()
        local = max(1, total_heads // tp_size)
        first = (
            rank * local if total_heads >= tp_size else rank // (tp_size // total_heads)
        )
        per_head = loaded.shape[dim] // total_heads
        shard = loaded.narrow(dim, first * per_head, local * per_head)
        if transform is not None:
            transform(param, shard)
        else:
            default_weight_loader(param, shard)

    return load


def _load_conv_taps(param: torch.Tensor, conv_weight: torch.Tensor) -> None:
    """Depthwise Conv1d weight ``[C, 1, K]`` (last tap on the current token)
    -> taps ``[K, C]`` indexed by lag."""
    default_weight_loader(param, conv_weight[:, 0, :].flip(-1).t())


def _load_query(param: torch.Tensor, query: torch.Tensor) -> None:
    """Attention-residual queries: ``[hidden]`` or ``[3, hidden]`` ->
    ``[num_queries, hidden]``."""
    default_weight_loader(param, query.reshape(param.shape))


def _rows_loader(start: int) -> WeightLoader:
    """Loads a checkpoint tensor into rows ``[start, start + len)`` and its
    leading columns of the parameter."""

    def load(param: torch.Tensor, loaded: torch.Tensor) -> None:
        rows = param.data.narrow(0, start, loaded.shape[0])
        rows.narrow(1, 0, loaded.shape[1]).copy_(loaded)

    return load


def _parameter(
    shape: tuple[int, ...], dtype: torch.dtype, loader: WeightLoader | None = None
) -> nn.Parameter:
    param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
    if loader is not None:
        set_weight_attrs(param, {"weight_loader": loader})
    return param


def _kv_head_linear(
    input_size: int, total_heads: int, head_size: int, quant_config, prefix: str
) -> ReplicatedLinear:
    """A projection onto this rank's KV heads (replicated past TP = heads)."""
    local = max(1, total_heads // get_tensor_model_parallel_world_size())
    layer = ReplicatedLinear(
        input_size,
        local * head_size,
        bias=False,
        quant_config=quant_config,
        prefix=prefix,
    )
    # pyrefly: ignore[missing-attribute]
    layer.weight.weight_loader = head_shard_loader(total_heads)
    return layer


def _whole(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """The tensor whose consecutive row parts are ``parts``."""
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def settle(terms: Sequence[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """The residual stream state whose pending terms (``h + a + out``, a layer's
    output) are ``terms``: summed in fp32 in order and rounded to ``dtype``,
    as the residual add rounds it."""
    if len(terms) == 1:
        return terms[0]
    return functools.reduce(torch.add, (t.float() for t in terms)).to(dtype)


def _project(layer: nn.Module, parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """``layer``'s output of the rows given as consecutive row parts, one
    call per part."""
    return _whole([layer(x)[0] for x in parts])


def _fused_inputs_supported(config: Inkling2LoopTextConfig) -> bool:
    """Whether ``attn_res``'s fused ops take every layer input of the model:
    the most blocks an input mixes (the MoE input of a block boundary also
    mixes the layer input ``h``) and the most message blocks, as
    ``Inkling2LoopModel.forward`` builds them."""
    core = config.loop_core_layers
    blocks = message_blocks = most_blocks = most_message_blocks = 0
    pre_loop = None
    for i in config.visit_layer_ids:
        if core and i == core.start:
            if pre_loop is None:
                pre_loop = blocks
            else:
                message_blocks, blocks = blocks - pre_loop - 1, pre_loop
        boundary = i % config.n_layers_per_attn_res_block == 0
        most_blocks = max(most_blocks, blocks + boundary)
        if pre_loop is not None and message_blocks and i in core:
            most_message_blocks = max(most_message_blocks, message_blocks)
        blocks += boundary
    return attn_res.supports(config.hidden_size, most_blocks, most_message_blocks)


class Inkling2RMSNorm(nn.Module):
    """Holds an RMSNorm weight; ``rms_norm`` applies it."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps, out_dtype)


class Inkling2VisitCaches(nn.Module):
    """The paged KV cache and conv states of one layer visit.

    ``prefix`` carries the visit index as its only integer: vLLM binds a KV
    cache per layer index (``extract_layer_index``), so the passes of a core
    layer each get their own.
    """

    def __init__(self, vllm_config: VllmConfig, prefix: str, layer_id: int) -> None:
        super().__init__()
        config = _config(vllm_config)
        is_local = layer_id in config.local_layer_ids
        num_heads = (
            config.swa_num_attention_heads if is_local else config.num_attention_heads
        )
        head_dim = config.swa_head_dim if is_local else config.head_dim
        tp_size = get_tensor_model_parallel_world_size()
        num_kv_heads = _local_kv_heads(config)
        self.window = config.sliding_window_size if is_local else None
        self.conv_state = Inkling2ConvState(
            vllm_config,
            f"{prefix}.conv_state",
            kv_channels=num_kv_heads * head_dim,
            hidden_size=config.hidden_size,
            kernel_size=config.sconv_kernel_size,
        )
        # Owns the paged KV cache and its spec (sliding window or full); never
        # called, ops.attention reads and writes the cache.
        self.attn = Attention(
            num_heads // tp_size,
            head_dim,
            scale=head_dim**-0.5,
            num_kv_heads=num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            per_layer_sliding_window=self.window,
            attn_type=AttentionType.DECODER,
            prefix=f"{prefix}.attn",
        )


class Inkling2Attention(nn.Module):
    """Relative-bias, sink and gated-output attention of one layer.

    Local layers run static short convs on k and v; global layers run dynamic
    ones (per-token taps projected from the k / v input), and log-scale q and
    the relative states by ``tau``.
    """

    def __init__(self, vllm_config: VllmConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        config = _config(vllm_config)
        quant_config = vllm_config.quant_config
        self.is_local = layer_id in config.local_layer_ids
        num_heads = (
            config.swa_num_attention_heads
            if self.is_local
            else config.num_attention_heads
        )
        num_kv_heads = (
            config.swa_num_key_value_heads
            if self.is_local
            else config.num_key_value_heads
        )
        self.head_dim = config.swa_head_dim if self.is_local else config.head_dim
        tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = max(1, num_kv_heads // tp_size)
        self.kernel_size = config.sconv_kernel_size
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_clip = config.rel_l2_clip_threshold
        self.eps = config.rms_norm_eps
        self.scale = self.head_dim**-0.5
        hidden = config.hidden_size

        def column(output_size: int, name: str) -> ColumnParallelLinear:
            return ColumnParallelLinear(
                hidden,
                output_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.{name}",
            )

        self.wq_du = column(num_heads * self.head_dim, "wq_du")
        self.wr_du = column(num_heads * config.d_rel, "wr_du")
        self.gate_attn = column(num_heads * self.head_dim, "gate_attn")
        self.attn_sink_proj = column(num_heads, "attn_sink_proj")
        self.wk_dv = _kv_head_linear(
            hidden, num_kv_heads, self.head_dim, quant_config, f"{prefix}.wk_dv"
        )
        self.wv_dv = _kv_head_linear(
            hidden, num_kv_heads, self.head_dim, quant_config, f"{prefix}.wv_dv"
        )
        self.wo_ud = RowParallelLinear(
            num_heads * self.head_dim,
            hidden,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.wo_ud",
        )
        dtype = vllm_config.model_config.dtype
        self.q_scale = _parameter(
            (self.num_heads, self.head_dim), dtype, head_shard_loader(num_heads)
        )
        self.r_scale = _parameter(
            (self.num_heads, config.d_rel), dtype, head_shard_loader(num_heads)
        )
        self.rel_proj = _parameter((config.d_rel, config.rel_extent), dtype)
        kv_channels = self.num_kv_heads * self.head_dim
        taps_loader = (
            head_shard_loader(num_kv_heads, transform=_load_conv_taps)
            if self.is_local
            else head_shard_loader(num_kv_heads, dim=1)
        )
        self.k_taps = _parameter((self.kernel_size, kv_channels), dtype, taps_loader)
        self.v_taps = _parameter((self.kernel_size, kv_channels), dtype, taps_loader)
        self.k_dyn_proj = self.v_dyn_proj = None
        if not self.is_local:
            self.k_dyn_proj = _kv_head_linear(
                hidden, num_kv_heads, self.kernel_size, quant_config, f"{prefix}.k_dyn"
            )
            self.v_dyn_proj = _kv_head_linear(
                hidden, num_kv_heads, self.kernel_size, quant_config, f"{prefix}.v_dyn"
            )

    def _dynamic_taps(
        self, proj: ReplicatedLinear | None, xs: Sequence[torch.Tensor]
    ) -> torch.Tensor | None:
        if proj is None:
            return None
        taps = _project(proj, xs)
        return taps.float().view(-1, self.num_kv_heads, self.kernel_size)

    def forward(
        self,
        xq: Sequence[torch.Tensor],
        xk: Sequence[torch.Tensor],
        xv: Sequence[torch.Tensor],
        tau: torch.Tensor | None,
        caches: Inkling2VisitCaches,
    ) -> tuple[list[torch.Tensor], ConvPlanes | None]:
        """The attention output of inputs given as consecutive row parts,
        projected per part (each part with its own all-reduce), and the
        visit's conv-state planes (``Inkling2ConvState.conv_pair``). The input
        projections run per part too, so a part's projections need not wait
        for the other parts."""
        num_parts, dtype = len(xq), xq[0].dtype
        num_tokens = sum(x.shape[0] for x in xq)
        conv_state = caches.conv_state
        q = _project(self.wq_du, xq)
        q = l2_clip(q.view(num_tokens, self.num_heads, -1), self.qk_clip, self.q_scale)
        rel = _project(self.wr_du, xq)
        rel = l2_clip(
            rel.view(num_tokens, self.num_heads, -1), self.rel_clip, self.r_scale
        )
        q, rel = q.to(dtype), rel.to(dtype)
        if tau is not None:
            q = (q.float() * tau[:, None, None]).to(dtype)
            rel = (rel.float() * tau[:, None, None]).to(dtype)

        k = _project(self.wk_dv, xk)
        v = _project(self.wv_dv, xv)
        dyn_taps = None
        if not self.is_local:
            dyn_taps = (
                self._dynamic_taps(self.k_dyn_proj, xk),
                self._dynamic_taps(self.v_dyn_proj, xv),
            )
        k, v, planes = conv_state.conv_pair(
            (k, v), (self.k_taps, self.v_taps), ConvStream.KEY, dyn_taps
        )
        k = l2_clip(k.view(num_tokens, self.num_kv_heads, -1), self.qk_clip).to(dtype)
        v = rms_norm(v.view(num_tokens, self.num_kv_heads, -1), None, self.eps, dtype)
        sink = _project(self.attn_sink_proj, xq)

        out = self._attend(q, k, v, rel, sink, caches)
        # Gated per part, so each part's gate stays fused into its projection.
        parts = zip(
            out.reshape(num_tokens, -1).chunk(num_parts),
            (self.gate_attn(x)[0] for x in xq),
            strict=True,
        )
        return [
            self.wo_ud((o.float() * torch.sigmoid(g.float())).to(dtype))[0]
            for o, g in parts
        ], planes

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel: torch.Tensor,
        sink: torch.Tensor,
        caches: Inkling2VisitCaches,
    ) -> torch.Tensor:
        kv_cache = caches.attn.kv_cache
        metadata = runtime_metadata(caches.attn.layer_name)
        if metadata is None or kv_cache.numel() == 0:
            # Profile run: no KV cache yet.
            return torch.zeros_like(q)
        return attention.inkling2_attention(
            q,
            k,
            v,
            rel,
            self.rel_proj,
            sink,
            kv_cache,
            block_tables=metadata.block_tables,
            seq_lens=metadata.seq_lens,
            query_start_loc=metadata.query_start_loc,
            request_distribution=metadata.request_distribution,
            sm_scale=self.scale,
            sliding_window=caches.window,
        )


class Inkling2MoE(nn.Module):
    """Routed experts, top-k by sigmoid score + bias (fp32 router), the
    renormalized weights scaled by ``route_scale``, and the softcapped SwiGLU
    ``softcap(g, 4) * sigmoid(g) * softcap(u, 25)`` (the GMM "situ" act)."""

    def __init__(self, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        config = _config(vllm_config)
        if config.n_shared_experts or not config.use_gate_bias:
            raise NotImplementedError(
                "Inkling2 on TPU supports routed experts with a gate bias and no "
                "shared expert, as in the released checkpoints."
            )
        if not (config.mlp_gate_softcap > 0 and config.mlp_up_softcap > 0):
            raise NotImplementedError(
                "Inkling2 on TPU needs positive mlp_gate_softcap and mlp_up_softcap."
            )
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        e_score_correction_bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.gate.register_parameter("e_score_correction_bias", e_score_correction_bias)
        self.experts = FusedMoEFactory(
            gate=self.gate,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            scoring_func="sigmoid",
            e_score_correction_bias=e_score_correction_bias,
            routed_scaling_factor=config.route_scale,
            activation="situ",
            activation_situ_beta=config.mlp_gate_softcap,
            activation_situ_linear_beta=config.mlp_up_softcap,
            router_logits_dtype=self.gate.out_dtype,
            prefix=f"{prefix}.experts",
        )

    def forward(self, parts: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """The output of each consecutive row block of the input, each block
        with its own all-reduce. Rows are independent through routing, the
        expert GEMMs and the combine; only the all-reduce's summation order
        over the ranks moves with a row's position in its block (outputs
        within a bf16 ulp or two)."""
        # Given a gate, the runner computes the router logits from x itself.
        return [self.experts(hidden_states=x, router_logits=x) for x in parts]


class Inkling2MessageGate(nn.Module):
    """``(1 - forget) * x + gain * message`` with ``forget, gain = tanh(W
    down(cat[rms(x), rms(message)]))``, fp32 except the bf16 down projection.

    Replicated under TP (rank ``gate_rank`` = 64). ``forget_gain`` stacks the
    forget and gain projections; their bf16 checkpoint values times the bf16
    down output sum exactly in the fp32 accumulator, as transformers' fp32
    projections compute. Its columns past ``rank`` are zero padding to whole
    128-lane tiles: unpadded, XLA lays the ``[2H, 64]`` weight out column-major
    and relays it out for the fused kernel on every step.
    """

    def __init__(self, hidden_size: int, rank: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.eps = eps
        self.rank = rank
        self.down_weight = _parameter((rank, 2 * hidden_size), dtype)
        self.forget_gain = _parameter((2 * hidden_size, -(-rank // 128) * 128), dtype)
        self.forget_gain.data.zero_()
        set_weight_attrs(
            self.forget_gain,
            {
                "forget_loader": _rows_loader(0),
                "gain_loader": _rows_loader(hidden_size),
            },
        )

    def forward(self, x: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        x, message = x.float(), message.float()
        dtype = self.down_weight.dtype
        g = torch.cat(
            [
                rms_norm(x, None, self.eps, dtype),
                rms_norm(message, None, self.eps, dtype),
            ],
            dim=-1,
        )
        g = torch.nn.functional.linear(g, self.down_weight)
        forget_gain = self.forget_gain[:, : self.rank]
        forget, gain = torch.tanh(fp32_accumulate_matmul_nt(g, forget_gain)).chunk(
            2, dim=-1
        )
        return (1 - forget) * x + gain * message


class Inkling2DecoderLayer(nn.Module):
    """One decoder layer's weights; its caches come per visit."""

    def __init__(self, vllm_config: VllmConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        config = _config(vllm_config)
        self.is_local = layer_id in config.local_layer_ids
        self.is_block_boundary = layer_id % config.n_layers_per_attn_res_block == 0
        self.eps = config.rms_norm_eps
        hidden = config.hidden_size
        dtype = vllm_config.model_config.dtype
        self.attn = Inkling2Attention(vllm_config, layer_id, f"{prefix}.attn")
        input_norms = (
            ("attn_norm",)
            if self.is_local
            else ("q_input_norm", "k_input_norm", "v_input_norm")
        )
        self.input_norms = nn.ModuleDict(
            {name: Inkling2RMSNorm(hidden, self.eps) for name in input_norms}
        )
        self.mlp_norm = Inkling2RMSNorm(hidden, self.eps)
        taps_shape = (config.sconv_kernel_size, hidden)
        self.attn_taps = _parameter(taps_shape, dtype, _load_conv_taps)
        self.mlp_taps = _parameter(taps_shape, dtype, _load_conv_taps)
        self.mlp = Inkling2MoE(vllm_config, f"{prefix}.mlp")
        # Block attention-residual queries (fp32); layer 0 has no input mix.
        self.attn_query = (
            _parameter((len(input_norms), hidden), torch.float32, _load_query)
            if layer_id
            else None
        )
        self.mlp_query = _parameter((1, hidden), torch.float32, _load_query)
        self.fusable = _fused_inputs_supported(config)
        self.message_gates = (
            nn.ModuleDict(
                {
                    kind: Inkling2MessageGate(
                        hidden, config.loop_gate_rank, self.eps, dtype
                    )
                    for kind in MESSAGE_KINDS
                }
            )
            if layer_id in config.loop_core_layers
            else None
        )

    def forward(
        self,
        h_parts: Sequence[Sequence[torch.Tensor]],
        blocks: Sequence[torch.Tensor],
        tau: torch.Tensor | None,
        caches: Inkling2VisitCaches,
        num_tokens: torch.Tensor,
        message_source: tuple[Sequence[torch.Tensor], torch.Tensor] | None = None,
        message_queries: torch.Tensor | None = None,
    ) -> tuple[list[list[torch.Tensor]], list[torch.Tensor]]:
        """``h_parts`` the layer input as consecutive row parts (one, or a big
        step's halves: ``Inkling2LoopModel.forward``), each as the pending
        terms of the residual stream (``settle``), ``blocks`` the completed
        blocks so far, ``num_tokens`` the step's real tokens (int32 ``[1]``);
        a core layer's pass >= 1 reads its (q, k, v, mlp) messages from
        ``message_source`` (the previous pass's blocks and output) with
        ``message_queries``. Returns the layer output's pending terms in the
        same row parts, and the layer input's parts.

        Each part runs its own layer inputs, attention output projection (and
        all-reduce), convs and MoE (and all-reduce); only the attention core
        takes all rows. So one part's work runs while the other part's
        all-reduces are in flight."""
        num_parts = len(h_parts)
        dtype = h_parts[0][0].dtype
        gates = self.message_gates
        if message_source is not None:
            assert gates is not None and message_queries is not None
        fused = self.fusable
        norms = list(self.input_norms.values())
        messages = None
        if message_source is not None and not fused:
            messages = attn_res.block_attn_res(
                *message_source, message_queries, self.eps
            )
        if fused and self.attn_query is not None:
            part_inputs = []
            for part, terms in enumerate(h_parts):
                # Only a row-half step's second half sums its residual in the
                # kernel. Its XLA add ran after the second half's MoE
                # all-reduce, on the critical path. The first half's add runs
                # while that all-reduce is in flight, and without it XLA
                # waited for the all-reduce before the first half's input
                # (+2.1 ms per 8192-token step); on the decode buckets the
                # kernel sums cost the 32-token step ~0.1 ms in neighbouring
                # ops (microbenchmark).
                pending = part > 0 and len(terms) > 1
                if not pending:
                    terms = [settle(terms, dtype)]
                inputs = self._fused_inputs(
                    blocks=blocks,
                    partial=terms,
                    queries=self.attn_query,
                    norms=norms,
                    num_tokens=num_tokens,
                    message_source=message_source,
                    message_queries=message_queries,
                    kinds=MESSAGE_KINDS[:3],
                    row_part=(part, num_parts),
                    pending=pending,
                )
                part_inputs.append(inputs if pending else [*inputs, terms[0]])
            xq, xk, xv, input_parts = (list(x) for x in zip(*part_inputs, strict=True))
            h = _whole(input_parts)
        else:
            input_parts = [settle(terms, dtype) for terms in h_parts]
            h = _whole(input_parts)
            if self.attn_query is None:
                inputs = [h] * len(norms)
            else:
                inputs = list(
                    attn_res.block_attn_res(blocks, h, self.attn_query, self.eps)
                )
            if self.is_local:
                inputs, norms = inputs * 3, norms * 3
            if messages is not None:
                assert gates is not None
                inputs = [
                    gates[kind](x, m)
                    for kind, x, m in zip(MESSAGE_KINDS, inputs, messages, strict=False)
                ]
            xq, xk, xv = (
                list(norm(x, dtype).chunk(num_parts))
                for norm, x in zip(norms, inputs, strict=True)
            )
        # planes: the visit's conv states, read once by the key/value convs
        # and written once by the MoE-output conv.
        a_parts, planes = self.attn(xq, xk, xv, None if self.is_local else tau, caches)
        a_parts, planes = caches.conv_state.conv_rows(
            a_parts, self.attn_taps, ConvStream.ATTN_OUT, planes
        )

        if self.is_block_boundary:
            blocks = [*blocks, h]
            residuals = [[] for _ in input_parts]
        else:
            residuals = [[h_part] for h_part in input_parts]
        if fused:
            mlp_parts = [
                self._fused_inputs(
                    blocks=blocks,
                    partial=[*residual, a_part],
                    queries=self.mlp_query,
                    norms=[self.mlp_norm],
                    num_tokens=num_tokens,
                    message_source=message_source,
                    message_queries=message_queries,
                    kinds=MESSAGE_KINDS[3:],
                    row_part=(part, num_parts),
                )[0]
                for part, (residual, a_part) in enumerate(
                    zip(residuals, a_parts, strict=True)
                )
            ]
        else:
            partials = [
                functools.reduce(torch.add, (t.float() for t in [*residual, a_part]))
                for residual, a_part in zip(residuals, a_parts, strict=True)
            ]
            (mlp_x,) = attn_res.block_attn_res(
                blocks, _whole(partials), self.mlp_query, self.eps
            )
            if messages is not None:
                assert gates is not None
                mlp_x = gates["mlp"](mlp_x, messages[3])
            mlp_parts = list(self.mlp_norm(mlp_x, dtype).chunk(num_parts))
        parts = self.mlp(mlp_parts)
        parts, planes = caches.conv_state.conv_rows(
            parts, self.mlp_taps, ConvStream.MLP_OUT, planes
        )
        assert planes is None, "the MoE-output conv writes the visit's conv state"
        return [
            [*residual, a_part, out]
            for residual, a_part, out in zip(residuals, a_parts, parts, strict=True)
        ], input_parts

    def _fused_inputs(
        self,
        blocks: Sequence[torch.Tensor],
        partial: Sequence[torch.Tensor],
        queries: torch.Tensor,
        norms: Sequence[Inkling2RMSNorm],
        num_tokens: torch.Tensor,
        message_source: tuple[Sequence[torch.Tensor], torch.Tensor] | None,
        message_queries: torch.Tensor | None,
        kinds: Sequence[str],
        row_part: tuple[int, int] = (0, 1),
        pending: bool = False,
    ) -> list[torch.Tensor]:
        """The kernel path of a layer input: one output per message kind
        (local layers norm their one mix three times), of the rows of
        ``row_part``, then with ``pending`` (``partial`` the residual
        stream's pending terms) the summed stream state
        (``attn_res.fused_layer_input``)."""
        weights = [norm.weight for norm in norms]
        if len(weights) < len(kinds):
            weights = weights * len(kinds)
        gates = None
        if message_source is not None:
            assert self.message_gates is not None and message_queries is not None
            modules = [self.message_gates[kind] for kind in kinds]
            gates = attn_res.MessageGates(
                blocks=message_source[0],
                last=message_source[1],
                queries=message_queries,
                query_offset=MESSAGE_KINDS.index(kinds[0]),
                down=[m.down_weight for m in modules],
                forget_gain=[m.forget_gain for m in modules],
            )
        elif len(norms) < len(kinds):
            # Ungated local layers: q, k and v read the same normed mix.
            weights = weights[:1]
        outs = attn_res.fused_layer_input(
            blocks,
            partial,
            queries,
            weights,
            num_tokens,
            self.eps,
            gates,
            row_part,
            pending,
        )
        last = [outs.pop()] if pending else []
        return outs * (len(kinds) // len(outs)) + last


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": 0,
        "inputs_embeds": 0,
    }
)
class Inkling2LoopModel(nn.Module):
    """The looped decoder stack; returns the final-normed hidden states."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _config(vllm_config)
        # Keys the compile cache directory (see
        # _patch_vllm_compile_prefix_isolation).
        self.prefix = prefix
        self.config = config
        self.eps = config.rms_norm_eps
        hidden = config.hidden_size
        self.embed = VocabParallelEmbedding(
            config.padded_vocab_size,
            hidden,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.embed",
        )
        self.embed_norm = Inkling2RMSNorm(hidden, self.eps)
        self.layers = nn.ModuleList(
            Inkling2DecoderLayer(vllm_config, idx, prefix=f"{prefix}.layers.{idx}")
            for idx in range(config.num_hidden_layers)
        )
        # The decoder layer of each visit, in execution order.
        self.visit_layer_ids = tuple(config.visit_layer_ids)
        self.visits = nn.ModuleList(
            Inkling2VisitCaches(vllm_config, f"{prefix}.visits.{visit}", layer_id)
            for visit, layer_id in enumerate(self.visit_layer_ids)
        )
        self.norm = Inkling2RMSNorm(hidden, self.eps)
        self.output_query = _parameter((1, hidden), torch.float32, _load_query)
        self.fusable = _fused_inputs_supported(config)
        self.row_halves = row_halves_allowed(hidden, vllm_config.model_config.dtype)
        # The (q, k, v, mlp) message queries of each core layer.
        self.message_queries = (
            _parameter(
                (len(config.loop_core_layers), len(MESSAGE_KINDS), hidden),
                torch.float32,
            )
            if config.loop_core_layers
            else None
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed(input_ids)
        return self.embed_norm(embeds, embeds.dtype)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        tau = None
        if self.config.log_scaling_n_floor is not None:
            tau = log_scaling_tau(
                positions,
                self.config.log_scaling_n_floor,
                self.config.log_scaling_alpha,
            )
        layers = cast(Sequence[Inkling2DecoderLayer], self.layers)
        visits = cast(Sequence[Inkling2VisitCaches], self.visits)
        core = self.config.loop_core_layers
        step_tokens = inputs_embeds.shape[0]
        # Big steps (ROW_HALVES_MIN_TOKENS) carry the hidden state in row
        # halves between the layers.
        num_parts = 2 if self.row_halves and _big_step(step_tokens) else 1
        # Each part as the pending terms of the residual stream (``settle``).
        h_parts = [[x] for x in inputs_embeds.chunk(num_parts)]
        blocks: list[torch.Tensor] = []
        dtype = inputs_embeds.dtype
        metadata = runtime_metadata(visits[0].attn.layer_name)
        num_tokens = attn_res.real_tokens(
            None if metadata is None else metadata.query_start_loc,
            None if metadata is None else metadata.request_distribution,
            step_tokens,
            inputs_embeds.device,
        )
        pre_loop: tuple[list[list[torch.Tensor]], list[torch.Tensor]] | None = None
        message_source: tuple[list[torch.Tensor], torch.Tensor] | None = None
        for visit, i in enumerate(self.visit_layer_ids):
            if i == core.start and core:
                if pre_loop is None:
                    pre_loop = h_parts, blocks
                else:
                    # Pass >= 1 restarts from the prelude's output and reads
                    # the previous pass: its blocks past its first core block
                    # (whose input, the prelude's output, every pass shares)
                    # and its output.
                    message_source = (
                        blocks[len(pre_loop[1]) + 1 :],
                        _whole([settle(terms, dtype) for terms in h_parts]),
                    )
                    h_parts, blocks = pre_loop
            gated = message_source is not None and i in core
            if gated:
                assert self.message_queries is not None
            h_parts, layer_input = layers[i](
                h_parts,
                blocks,
                tau,
                visits[visit],
                num_tokens,
                message_source if gated else None,
                self.message_queries[i - core.start] if gated else None,
            )
            if layers[i].is_block_boundary:
                blocks = [*blocks, _whole(layer_input)]
        h = _whole([settle(terms, dtype) for terms in h_parts])
        if self.fusable:
            (final,) = attn_res.fused_layer_input(
                blocks, [h], self.output_query, [self.norm.weight], num_tokens, self.eps
            )
            return final
        (final,) = attn_res.block_attn_res(blocks, h, self.output_query, self.eps)
        return self.norm(final, h.dtype)


class Inkling2LoopForConditionalGeneration(nn.Module, HasInnerState, IsHybrid):
    """Inkling2 loop text model; the checkpoint's vision tower and MTP draft
    are not served."""

    variant = "default"

    # Checkpoint name pieces -> parameter name pieces, applied in order.
    _renames = (
        ("model.llm.unembed.", "lm_head."),
        ("model.llm.", "model."),
        (".q_l2_clip.scale", ".q_scale"),
        (".rel_l2_clip.scale", ".r_scale"),
        (".rel_logits_proj.proj", ".rel_proj"),
        (".k_sconv.weight_proj", ".k_dyn_proj.weight"),
        (".v_sconv.weight_proj", ".v_dyn_proj.weight"),
        (".k_sconv.weight", ".k_taps"),
        (".v_sconv.weight", ".v_taps"),
        (".k_sconv.static_w", ".k_taps"),
        (".v_sconv.static_w", ".v_taps"),
        (".attn_sconv.weight", ".attn_taps"),
        (".mlp_sconv.weight", ".mlp_taps"),
        (".attn_norm.", ".input_norms.attn_norm."),
        (".q_input_norm.", ".input_norms.q_input_norm."),
        (".k_input_norm.", ".input_norms.k_input_norm."),
        (".v_input_norm.", ".input_norms.v_input_norm."),
        (".mlp.gate.bias", ".mlp.gate.e_score_correction_bias"),
        (".mlp.experts.", ".mlp.experts.routed_experts."),
        (".controllers.attn.", ".message_gates.q."),
        (".controllers.", ".message_gates."),
        ("model.attn_res.output_query", "model.output_query"),
    )
    _attn_res_query = re.compile(r"^model\.attn_res\.(attn|mlp)_queries\.(\d+)$")
    _layer_index = re.compile(r"^model\.layers\.(\d+)\.")
    # forget_weight / gain_weight -> the rows of forget_gain they load into.
    _gate_projection = re.compile(r"\.(forget|gain)_weight$")
    # Message-query checkpoint tensors [2 * core layers, hidden]: rows 2l and
    # 2l + 1 are core layer l's queries for these messages.
    _message_queries = {
        "model.middle_cycle_cross_pass_queries": (
            MESSAGE_KINDS.index("q"),
            MESSAGE_KINDS.index("mlp"),
        ),
        "model.middle_cycle_cross_pass_kv_queries": (
            MESSAGE_KINDS.index("k"),
            MESSAGE_KINDS.index("v"),
        ),
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _config(vllm_config)
        self.config = config
        self.model = Inkling2LoopModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.padded_vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.lm_head.quant_method = Inkling2LMHeadMethod()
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
    ) -> torch.Tensor:
        assert intermediate_tensors is None, "TPUInkling2LoopConfig rejects PP"
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_model_all_reduce(self) -> Inkling2AllReduce:
        """`tpu_communicator.SupportsModelAllReduce`: the decode all-reduces
        on the direct Pallas all-reduce."""
        return Inkling2AllReduce()

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        config = _config(vllm_config)
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        kv_heads = max(1, config.num_key_value_heads // tp_size)
        head_dim = max(config.head_dim, config.swa_head_dim)
        return (
            conv_state_shape(
                kv_channels=kv_heads * head_dim,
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
        """The parameter a text-model checkpoint tensor loads into; None for
        tensors the model does not serve (vision tower; MTP draft tensors,
        which have no ``model.llm.`` prefix; layers past
        ``num_hidden_layers``)."""
        if not name.startswith("model.llm."):
            return None
        for old, new in self._renames:
            name = name.replace(old, new)
        if name in self._message_queries:
            # A plain stack (no loop_config) serves no messages.
            return "model.message_queries" if self.config.loop_core_layers else None
        if (match := self._attn_res_query.match(name)) is not None:
            kind, index = match.group(1), int(match.group(2))
            # attn_queries.j mixes the input of layer j + 1 (layer 0 has none).
            layer = index + 1 if kind == "attn" else index
            name = f"model.layers.{layer}.{kind}_query"
        name = self._gate_projection.sub(".forget_gain", name)
        if (match := self._layer_index.match(name)) is not None and int(
            match.group(1)
        ) >= self.config.num_hidden_layers:
            return None
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        # Checkpoint tensors loaded into each parameter; message_queries and
        # every forget_gain take two.
        sources: dict[str, set[str]] = {}
        for checkpoint_name, weight in weights:
            name = self.checkpoint_name_to_param(checkpoint_name)
            if name is None:
                continue
            if name not in params:
                raise ValueError(
                    f"Unexpected Inkling2 checkpoint tensor: {checkpoint_name}"
                )
            param = params[name]
            short_name = checkpoint_name.replace("model.llm.", "model.", 1)
            if (kinds := self._message_queries.get(short_name)) is not None:
                queries = weight.unflatten(0, (-1, len(kinds)))
                for j, kind in enumerate(kinds):
                    param.data[:, kind].copy_(queries[:, j])
            elif (match := self._gate_projection.search(checkpoint_name)) is not None:
                getattr(param, f"{match.group(1)}_loader")(param, weight)
            else:
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
            sources.setdefault(name, set()).add(checkpoint_name)
        incomplete = [
            name
            for name in params
            if len(sources.get(name, ()))
            < (2 if name.endswith((".message_queries", ".forget_gain")) else 1)
        ]
        if incomplete:
            raise ValueError(f"Missing Inkling2 checkpoint tensors for {incomplete}")
        return set(sources)
