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
"""Tencent Hy4-Flash (HYV4Flash) text backbone on TPU.

A TPU port of vLLM's `vllm/models/hy_v4_flash` (CUDA and ROCm; on vLLM's
main branch, not in the pinned vLLM 0.34.0) for the text modality:

- iHC residual: 4 parallel residual streams; each sub-block reduces them with
  sigmoid gates (`hc_pre`) and scatters its output back (`hc_post`); a head
  (`hc_head`) merges them before the final norm. The iHC kernel
  (`models/hy_v4_flash/kernels/hc.py`) runs all three.
- Attention (`attention.py`): gated MLA with learnable sinks on every layer;
  sliding-window (512) or IndexPool-selected (2048) positions.
- MLP: dense SwiGLU on layer 0, else a latent MoE (512 experts, top-16,
  sigmoid routing with a correction bias, clamped SwiGLU, 1536-dim latent)
  plus a shared expert; both followed by a sandwich RMSNorm. The dense
  SwiGLUs (layer 0, the shared experts) run `kernels/swiglu_mlp.py` when
  their weights are bf16.
- Engram (`engram.py`) on 4 layers, host-offloaded.

The vision tower and the DFly draft layers in the checkpoint are skipped.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import maybe_prefix
from vllm.model_executor.utils import set_weight_attrs
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.kernels import moe_dense_expert_w8 as dense_moe_kernel
from vllm_torchtpu.kernels.megablox.gmm_v2 import clamped_silu_activation
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4.deepseek_v4_indexer import (
    static_verify_q_len,
)
from vllm_torchtpu.layers.adapter.dp_vocab_parallel import DP_VOCAB_ATTR
from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
from vllm_torchtpu.layers.adapter.gated_mlp import GatedMLP
from vllm_torchtpu.layers.adapter.latent_moe import LatentMoE
from vllm_torchtpu.layers.adapter.linear_common import KEEP_VLLM_LAYOUT_ATTR
from vllm_torchtpu.layers.adapter.moe_tp_decode import moe_tp_decode_supported
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    VllmFp8MoEMethodTPU,
    moe_owns_collectives,
)
from vllm_torchtpu.layers.adapter.quantization.unquantized import (
    VllmUnquantizedLinearMethod,
)
from vllm_torchtpu.layers.adapter.routing_moe import routing_moe_supported
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.hy_v4_flash import sequence_parallel as seqpar
from vllm_torchtpu.models.hy_v4_flash import settings
from vllm_torchtpu.models.hy_v4_flash.all_reduce import matmul_all_reduce
from vllm_torchtpu.models.hy_v4_flash.attention import (
    HyFlashAttention,
    keeps_unquantized_weights,
    quant_or_none,
)
from vllm_torchtpu.models.hy_v4_flash.config import HYV4FlashTextConfig
from vllm_torchtpu.models.hy_v4_flash.engram import EngramHasher, FlashEngram
from vllm_torchtpu.models.hy_v4_flash.kernels import engram_hash as engram_hash_kernel
from vllm_torchtpu.models.hy_v4_flash.kernels.engram_gather import num_tiles
from vllm_torchtpu.models.hy_v4_flash.ops import engram as engram_ops
from vllm_torchtpu.models.hy_v4_flash.ops.attention import compact_runs
from vllm_torchtpu.models.hy_v4_flash.ops.dense import (
    dense_matmul_add_op,
    dense_matmul_op,
    shared_expert_op,
    streamed_matmul_op,
    swiglu_mlp_op,
    vocab_embedding_op,
)
from vllm_torchtpu.models.hy_v4_flash.ops.hyper_connection import hc_op
from vllm_torchtpu.models.hy_v4_flash.ops.moe import dense_moe_op, router_op
from vllm_torchtpu.models.hy_v4_flash.param_bank import stacked_entries
from vllm_torchtpu.models.hy_v4_flash.tree import copy_tree_pages

logger = init_logger(__name__)

_SKIPPED_PREFIXES = ("vit.", "model.dfly_layers.", "model.mtp_layers.")
_LAYER = re.compile(r"model\.layers\.(\d+)\.")
# A MoE layer's shared-expert weight, after `load_weights` renames it.
_SHARED_WEIGHT = re.compile(
    r"model\.layers\.(\d+)\.mlp\.moe\.shared_experts\.(gate|up|down)_proj\.weight"
)


def _text_config(vllm_config: VllmConfig) -> HYV4FlashTextConfig:
    config = vllm_config.model_config.hf_text_config
    if not isinstance(config, HYV4FlashTextConfig):
        raise TypeError(
            "Hy4-Flash needs the TPU HYV4FlashTextConfig; got "
            f"{type(config).__qualname__}"
        )
    return config


@functools.cache
def dense_fp8_supported() -> bool:
    """Whether dense linears keep the checkpoint's FP8 weights.

    On chips whose MXU has no FP8 path (v6e), XLA ran FP8-weight matmuls at
    a fraction of HBM bandwidth when measured on a v6e-8, so the dense FP8
    linears load dequantized to bf16 (`HYV4FlashForCausalLM.load_weights`).
    """
    import jax.numpy as jnp

    from vllm_torchtpu.tpu_info import get_tpu_type, is_matmul_supported

    supported = is_matmul_supported(
        get_tpu_type(), jnp.bfloat16, jnp.float8_e4m3fn
    ) or is_matmul_supported(get_tpu_type(), jnp.float8_e4m3fn, jnp.float8_e4m3fn)
    if not supported:
        logger.info_once(
            "Hy4-Flash: this TPU has no FP8 matmul; dense FP8 linears load "
            "dequantized to bf16."
        )
    return supported


def dequantize_block_fp8(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """bf16 `weight * scale_inv` for a block-scaled FP8 `[out, in]` weight."""
    out_dim, in_dim = weight.shape
    block_out, block_in = block_size
    if scale_inv.shape != (-(-out_dim // block_out), -(-in_dim // block_in)):
        raise ValueError(
            f"Block scales {tuple(scale_inv.shape)} do not match weight "
            f"{tuple(weight.shape)} with blocks {block_size}"
        )
    scale = scale_inv.to(torch.float32)
    scale = scale.repeat_interleave(block_out, 0)[:out_dim]
    scale = scale.repeat_interleave(block_in, 1)[:, :in_dim]
    return (weight.to(torch.float32) * scale).to(torch.bfloat16)


def _fp8_config(vllm_config: VllmConfig) -> Fp8Config | None:
    """The checkpoint's block-FP8 quantization, or None when unquantized."""
    quant = vllm_config.quant_config
    if quant is None:
        return None
    if not isinstance(quant, Fp8Config):
        raise NotImplementedError(
            f"Hy4-Flash on TPU loads block-FP8 or unquantized checkpoints, got "
            f"{type(quant).__name__}"
        )
    return quant


def _skipped_modules(vllm_config: VllmConfig) -> frozenset[str]:
    """The checkpoint's unquantized modules, in this model's names."""
    quant = _fp8_config(vllm_config)
    names = quant.ignored_layers if quant is not None else ()
    return frozenset(n.removeprefix("language_model.model.") for n in names)


def gathers_with_kernel(embed: VocabParallelEmbedding) -> bool:
    """Whether the embedding kernel can stand in for `embed`'s forward: a bf16
    table with vLLM's plain method, sharded over the TP group alone, with no
    added (LoRA) vocabulary."""
    shard = embed.shard_indices
    return (
        type(embed.quant_method) is UnquantizedEmbeddingMethod
        and embed.weight.dtype == torch.bfloat16
        and not getattr(embed, DP_VOCAB_ATTR, False)
        and shard.added_vocab_start_index == shard.added_vocab_end_index
    )


class HCPre(nn.Module):
    """iHC reduction gates (`hc_fn`, `hc_scale`, `hc_base`); `HCLayer.mix`
    applies them with the fused kernel."""

    def __init__(self, config: HYV4FlashTextConfig) -> None:
        super().__init__()
        hc, hidden = config.hc_mult, config.hidden_size
        self.hc_fn = nn.Parameter(
            torch.zeros(2 * hc, hc * hidden, dtype=torch.float32), requires_grad=False
        )
        self.hc_scale = nn.Parameter(
            torch.zeros(2, dtype=torch.float32), requires_grad=False
        )
        self.hc_base = nn.Parameter(
            torch.zeros(2 * hc, dtype=torch.float32), requires_grad=False
        )


# A block's output before its RMSNorm, its post gates and that RMSNorm, not
# yet added to the residual streams.
Pending = tuple[torch.Tensor, torch.Tensor, RMSNorm]
# Each Engram layer's table rows read so far (`FlashEngram.gather`), one
# tensor per read in head order, and the live tokens.
EngramRows = tuple[list[list[torch.Tensor]], torch.Tensor]
# How many layers before its Engram layer each table-row read starts.
ENGRAM_GATHER_AHEAD = 2


# Where an Engram layer's table-row read starts: a layer, and whether after
# its attention instead of at its input.
GatherStart = tuple[int, bool]


def engram_gather_start(index: int, barriers: Iterable[int]) -> GatherStart:
    """Where the table-row read of the Engram in front of layer `index`
    starts: at the input of the layer `ENGRAM_GATHER_AHEAD` layers before
    it or, if any of `barriers` lie in between, after the last one's
    attention.

    In xprof traces on a v6e, XLA finishes a SparseCore call in flight
    before a conditional that makes SparseCore calls, such as the DSA
    layers' KV compaction in their attention (`ops/attention.py`
    `compact_runs`). A read started before one would stop the TensorCore
    there until its copies are done.
    """
    start = max(index - ENGRAM_GATHER_AHEAD, 0)
    last = max((b for b in barriers if start <= b < index), default=None)
    return (start, False) if last is None else (last, True)


def engram_gather_parts(
    index: int, barriers: Iterable[int], heads: int
) -> list[tuple[GatherStart, slice]]:
    """Where the SparseCore reads of the Engram in front of layer `index`
    start, by local head: all at `engram_gather_start`, unless that is after
    the attention of the layer right before, whose MLP alone is too short to
    hide them (after layer 0's attention at 96 requests on a v6e-8: 140 us
    against 296 us of copies). Then the first half of the heads starts at
    the input of the layer `ENGRAM_GATHER_AHEAD` before (their copies end
    before the barrier's SparseCore calls), and the rest after the barrier's
    attention.
    """
    barriers = tuple(barriers)
    start = engram_gather_start(index, barriers)
    if start != (index - 1, True) or heads < 2:
        return [(start, slice(0, heads))]
    half = heads // 2
    early = (max(index - ENGRAM_GATHER_AHEAD, 0), False)
    return [(early, slice(0, half)), (start, slice(half, heads))]


class HCLayer(nn.Module):
    def __init__(self, config: HYV4FlashTextConfig) -> None:
        super().__init__()
        self.hc_pre = HCPre(config)
        self._add_op = hc_op(config, add=True)
        self._mix_op = hc_op(config, add=False)

    def mix(
        self, hidden: torch.Tensor, norm: RMSNorm, pending: Pending | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`HCPre` and `norm` on the streams `[T, hc * d]` (or the one
        embedding stream `[T, d]` standing for all of them), after adding the
        previous block's output if pending: (streams, `norm(x)`, post).
        """
        pre = self.hc_pre
        entries = [(pre, "hc_scale"), (pre, "hc_base"), (norm, "weight")]
        if pending is None:
            stacks, indices = stacked_entries(hidden.device, *entries)
            x, post = self._mix_op(hidden, pre.hc_fn, *stacks, indices)
            return hidden, x, post
        out, post, out_norm = pending
        stacks, indices = stacked_entries(hidden.device, *entries, (out_norm, "weight"))
        *stacks, out_weight = stacks
        return self._add_op(hidden, out, post, out_weight, pre.hc_fn, *stacks, indices)


def _load_pre_gate_rows(param: torch.Tensor, loaded: torch.Tensor) -> None:
    """The checkpoint's `hc_head` gates into the pre-gate rows of an `HCPre`
    shaped parameter; the post-gate rows stay zero."""
    rows = param.shape[0] // 2
    assert loaded.shape == (rows, *param.shape[1:]), (loaded.shape, param.shape)
    param.data[:rows].copy_(loaded)


class HCHead(nn.Module):
    """The streams' merge before the final norm: `HCPre`'s reduction with pre
    gates only. The gates are stored in `HCPre`'s shapes with zero post-gate
    rows, so the iHC kernel runs it (`HYV4FlashModel.forward`)."""

    def __init__(self, config: HYV4FlashTextConfig) -> None:
        super().__init__()
        hc, hidden = config.hc_mult, config.hidden_size
        self.hc_head_fn = nn.Parameter(
            torch.zeros(2 * hc, hc * hidden, dtype=torch.float32),
            requires_grad=False,
        )
        self.hc_head_scale = nn.Parameter(
            torch.zeros(2, dtype=torch.float32), requires_grad=False
        )
        self.hc_head_base = nn.Parameter(
            torch.zeros(2 * hc, dtype=torch.float32), requires_grad=False
        )
        for param in (self.hc_head_fn, self.hc_head_scale, self.hc_head_base):
            set_weight_attrs(param, {"weight_loader": _load_pre_gate_rows})


class FlashGatedMLP(GatedMLP):
    """A SwiGLU `GatedMLP` that runs as one Pallas kernel when its linears keep
    bf16 weights (chips without an FP8 MXU). The kernel reads the gate and up
    rows in vLLM's `[out, in]` layout and the down projection as the TPU
    linear's method (`VllmUnquantizedLinearMethod`) stores it, `[in, out]`."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        *,
        quant_config,
        prefix: str,
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            hidden_size,
            intermediate_size,
            hidden_act,
            quant_config=quant_config,
            prefix=prefix,
            reduce_results=reduce_results,
        )
        linears = (self.gate_up_proj, self.down_proj)
        self.fused = hidden_act == "silu" and keeps_unquantized_weights(*linears)
        if self.fused:
            setattr(self.gate_up_proj, KEEP_VLLM_LAYOUT_ATTR, True)
            # vLLM's plain method keeps `[out, in]`; the TPU linear's stores
            # the weight `[in, out]` once loaded.
            if not isinstance(self.down_proj.quant_method, VllmUnquantizedLinearMethod):
                self.down_proj.quant_method = VllmUnquantizedLinearMethod()
            self._op = swiglu_mlp_op()

    def forward(
        self, hidden_states: torch.Tensor, sequence_parallel: bool = False
    ) -> torch.Tensor:
        reduces = self.down_proj.reduce_results and self.down_proj.tp_size > 1
        if not self.fused or sequence_parallel:
            out = super().forward(hidden_states, sequence_parallel)
            return seqpar.take(out) if reduces else out
        out = self._op(hidden_states, self.gate_up_proj.weight, self.down_proj.weight)
        return seqpar.reduce(out) if reduces else out


class DenseFeedForward(nn.Module):
    """Layer 0's dense SwiGLU (not clamped) with the sandwich post-norm."""

    def __init__(self, config: HYV4FlashTextConfig, quant_for, prefix: str) -> None:
        super().__init__()
        self.mlp = FlashGatedMLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_for(f"{prefix}.down_proj"),
            prefix=prefix,
        )
        self.post_fc2_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    @property
    def output_norm(self) -> RMSNorm:
        return self.post_fc2_norm

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        out = self.mlp(x)
        return self.post_fc2_norm(out) if normalize else out


class DenseMatmulLinearMethod(UnquantizedLinearMethod):
    """vLLM's unquantized method with the matmul as one Pallas kernel on the
    `[out, in]` weight. The result is cast once from the f32 accumulator to
    `out_dtype`: f32 router logits are not a bf16 product cast up."""

    def __init__(self, out_dtype: torch.dtype) -> None:
        super().__init__()
        self.out_dtype = out_dtype
        self._op = dense_matmul_op(out_dtype)
        # A bf16 result can take a bf16 addend in the same kernel.
        self._add_op = dense_matmul_add_op() if out_dtype == torch.bfloat16 else None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert bias is None and x.dim() == 2, (bias is None, x.shape)
        return self._op(x, layer.weight)

    def apply_with_addend(
        self, layer: torch.nn.Module, x: torch.Tensor, addend: torch.Tensor
    ) -> torch.Tensor:
        """`apply(layer, x) + addend` in one kernel, rounded as that bf16 add."""
        assert self._add_op is not None and x.dim() == 2, (self.out_dtype, x.shape)
        return self._add_op(x, layer.weight, addend)


def use_dense_matmul(linear: nn.Module | None, out_dtype: torch.dtype) -> bool:
    """Runs a bias-free bf16 `ReplicatedLinear` that has vLLM's plain
    unquantized method (the router gate, the latent projections) with the
    dense matmul kernel. Returns whether it does."""
    if not (
        isinstance(linear, ReplicatedLinear)
        and type(linear.quant_method) is UnquantizedLinearMethod
        and linear.bias is None
        and linear.weight.dtype == torch.bfloat16
    ):
        return False
    # pyrefly: ignore[bad-assignment]
    linear.quant_method = DenseMatmulLinearMethod(out_dtype)
    return True


# Lanes of the routing that `FlashMoE.forward_rows` all-gathers with its rows:
# the top-k ids, then the weights' bits, then zeros.
_ROUTING_WIDTH = 128
# The fewest tokens of a split-stream step whose MoE layers gather latent rows
# (`FlashMoE.latent_rows`).
_LATENT_MIN_TOKENS = 1024


# The routing that `FlashMoE._route_then_run` computed (before the all-gather,
# with split streams), `(weights, ids)` for every row, while its experts run.
_gathered_routing: tuple[torch.Tensor, torch.Tensor] | None = None


def _route_with_kernel(
    experts: nn.Module,
    op: Any,
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`select_experts`' routing for `experts` as one kernel call. The f32
    weights are cast to the MoE op's dtype where `select_experts` casts them.
    The correction bias goes as its stack (`param_bank.stacked_entries`).
    Inside `FlashMoE._route_then_run` the experts take its routing."""
    assert topk == experts.top_k and renormalize == experts.renormalize
    if _gathered_routing is not None:
        return _gathered_routing
    (bias,), index = stacked_entries(
        gating_output.device, (experts, "e_score_correction_bias")
    )
    return op(gating_output.float(), bias.float(), index)


def use_routing_kernel(experts: nn.Module) -> bool:
    """Routes a MoE layer's experts with the sigmoid routing kernel when the
    TPU `select_experts` would take its sigmoid, correction-bias path without
    expert groups. Returns whether it does."""
    grouped = experts.use_grouped_topk and (experts.num_expert_group or 1) > 1
    if (
        experts.custom_routing_function is not None
        or experts.scoring_func != "sigmoid"
        or experts.e_score_correction_bias is None
        or grouped
        or getattr(experts, "hash_indices_table", None) is not None
    ):
        return False
    op = router_op(
        experts.top_k, bool(experts.renormalize), float(experts.routed_scaling_factor)
    )
    experts.custom_routing_function = functools.partial(_route_with_kernel, experts, op)
    return True


class Fp8MoEKernelApply:
    """The routed experts' `apply_monolithic`: a step of up to
    `MAX_TOKENS` tokens routes with the layer's routing (the sigmoid routing
    kernel) and runs the FP8 MoE kernel; a larger step, or a layer that
    another TPU MoE path armed, runs the TPU FP8 method's."""

    def __init__(
        self,
        method: VllmFp8MoEMethodTPU,
        swiglu_limit: float | None,
        global_experts: int,
    ):
        self._method = method
        self._inner = method.apply_monolithic
        self._activation = (
            "silu" if swiglu_limit is None else clamped_silu_activation(swiglu_limit)
        )
        self._op = dense_moe_op(swiglu_limit, global_experts)

    def _takes(self, layer: nn.Module, x: torch.Tensor) -> bool:
        method = self._method
        rows = x.shape[0]
        # A branch on the token count: each side gets its own trace
        # (`compilation/shape_variants.py`).
        if not (
            x.dim() == 2
            and rows <= dense_moe_kernel.MAX_TOKENS
            and rows % 8 == 0
            and shape_variants.can_branch_on_token_count()
        ):
            return False
        if (
            method._use_adaptive_fused_moe
            or fused_moe_ep_supported(method)
            or routing_moe_supported(method)
            or moe_tp_decode_supported(method)
            or moe_owns_collectives()
            or layer.moe_config.is_sequence_parallel
        ):
            return False
        return (
            getattr(layer, "_experts_start", None) is not None
            and method._tpu_activation_str == self._activation
            and layer.w13_weight.dtype == torch.float8_e4m3fn
            and layer.w13_weight_scale_inv.dim() == 4
        )

    def __call__(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        **extra: Any,
    ) -> torch.Tensor:
        if extra or input_ids is not None or not self._takes(layer, x):
            return self._inner(
                layer=layer,
                x=x,
                router_logits=router_logits,
                input_ids=input_ids,
                **extra,
            )
        weights, ids = moe_routing.route(
            layer, x, router_logits, topk_weights_float32=True
        )
        padding = token_padding.get_padding_mask_for_tokens(x.shape[0])
        if padding is None:
            live = torch.ones(x.shape[0], dtype=torch.int32, device=x.device)
        else:
            live = torch.logical_not(padding).to(torch.int32)
        return self._op(
            x,
            ids,
            weights,
            live,
            layer._experts_start,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
        )


def use_fp8_moe_kernel(experts: nn.Module, swiglu_limit: float | None) -> bool:
    """Gives FP8 routed experts on the TPU FP8 MoE method the FP8 MoE kernel
    (`kernels/moe_dense_expert_w8.py`) for steps it takes. Returns whether it
    does."""
    method = experts.quant_method
    if not isinstance(method, VllmFp8MoEMethodTPU):
        return False
    # pyrefly: ignore[bad-assignment]
    method.apply_monolithic = Fp8MoEKernelApply(
        method, swiglu_limit, experts.moe_config.num_experts
    )
    logger.info_once(
        "Hy4-Flash: MoE steps of up to %d tokens run the FP8 MoE kernel",
        dense_moe_kernel.MAX_TOKENS,
    )
    return True


def combine_latent_moe(
    moe: LatentMoE,
    x: torch.Tensor,
    latent: torch.Tensor,
    shared: torch.Tensor | None = None,
) -> torch.Tensor:
    """What vLLM's MoE runner does after the routed experts of a latent MoE
    built with `caller_combines`: the up projection of their unreduced latent
    output, plus the shared expert's output, all-reduced once. With the dense
    matmul kernel the up projection adds the shared output itself, and in
    steps the two-shot reduces, the all-reduce runs in the same kernel.
    `shared` is the shared expert's partial output if the caller ran it."""
    up_proj = moe.routed_expert_up_proj
    assert moe.shared_experts is not None and up_proj is not None
    if shared is None:
        shared = moe.shared_experts(x)
    method = up_proj.quant_method
    if isinstance(method, DenseMatmulLinearMethod) and method.out_dtype == shared.dtype:
        if not seqpar.active():
            reduced = matmul_all_reduce(latent, up_proj.weight, shared)
            if reduced is not None:
                return reduced
        out = method.apply_with_addend(up_proj, latent, shared)
    else:
        out = up_proj(latent)[0] + shared
    return seqpar.reduce(out)


class FlashMoE(nn.Module):
    """Latent routed experts plus a shared expert, then the sandwich norm.
    The model combines them itself (`combine_latent_moe`), so the shared
    expert's output joins the up projection's kernel."""

    def __init__(
        self, config: HYV4FlashTextConfig, quant_config, quant_for, prefix: str
    ) -> None:
        super().__init__()
        shared = None
        if config.n_shared_experts:
            shared = FlashGatedMLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                config.hidden_act,
                quant_config=quant_for(f"{prefix}.shared_experts.down_proj"),
                prefix=f"{prefix}.shared_experts",
                reduce_results=False,
            )
        swiglu_limit = config.swiglu_limit
        self.moe = LatentMoE(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            intermediate_size=config.moe_intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=prefix,
            shared_experts=shared,
            scoring_func="sigmoid",
            renormalize=bool(config.norm_topk_prob),
            routed_scaling_factor=float(config.routed_scaling_factor),
            use_score_correction_bias=True,
            latent_size=config.routed_expert_hidden_size,
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            swiglu_limit=float(swiglu_limit) if swiglu_limit else None,
            caller_combines=shared is not None,
        )
        # The routed experts' dense linears; the fused-MoE runner calls the
        # latent projections as modules, so they keep their objects.
        use_dense_matmul(self.moe.gate, torch.float32)
        use_dense_matmul(self.moe.routed_expert_down_proj, torch.bfloat16)
        use_dense_matmul(self.moe.routed_expert_up_proj, torch.bfloat16)
        # With split streams a layer can route its own rows before the
        # all-gather (`forward_rows`).
        self.routes_rows = (
            use_routing_kernel(self.moe.experts.routed_experts)
            and self.moe.caller_combines
            and config.num_experts_per_tok <= _ROUTING_WIDTH // 2
        )
        use_fp8_moe_kernel(
            self.moe.experts.routed_experts,
            float(swiglu_limit) if swiglu_limit else None,
        )
        # In split-stream steps of `_LATENT_MIN_TOKENS` or more, the layer
        # projects its own rows to the latent before the all-gather and
        # reduce-scatters the experts' latent sums, so both rings carry 1,536
        # lanes instead of 3,072: 124 -> 84 us of a 1,024-token step's MoE
        # collectives and projections on a v6e-8. The shared expert then runs
        # on the rank's rows, on its full weights, which every rank keeps
        # (28 MiB a layer, loaded by `load_weights`).
        served = settings.active()
        self.latent_rows = (
            self.routes_rows
            and served.sequence_parallel
            and served.sp_latent_moe
            and isinstance(shared, FlashGatedMLP)
            and shared.fused
        )
        if self.latent_rows:
            assert shared is not None
            dtype = shared.gate_up_proj.weight.dtype
            inter = config.moe_intermediate_size * config.n_shared_experts
            hidden = config.hidden_size
            self.shared_gate_up_full = nn.Parameter(
                torch.empty(2 * inter, hidden, dtype=dtype), requires_grad=False
            )
            self.shared_down_full = nn.Parameter(
                torch.empty(inter, hidden, dtype=dtype), requires_grad=False
            )
            self._shared_slices_op = shared_expert_op(full=False)
            self._shared_full_op = shared_expert_op(full=True)
        self.combine_output_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    @property
    def output_norm(self) -> RMSNorm:
        return self.combine_output_norm

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        if self.routes_rows:
            out = self._route_then_run(x, gather=False)
        elif self.moe.caller_combines:
            out = combine_latent_moe(self.moe, x, self.moe(x))
        else:
            out = seqpar.take(self.moe(x))
        return self.combine_output_norm(out) if normalize else out

    def forward_rows(self, x: torch.Tensor) -> torch.Tensor:
        """`forward` without the norm, from this rank's rows `x` of split
        streams. The gate and the routing kernel run on these rows, and the
        all-gather of the rows carries their routing: ids and f32 weight bits
        in one `[rows, 128]` int32 tensor. A step of 1,024 tokens on a v6e-8
        routed every row on every rank (31 us of the gate and the routing
        kernel, 1.3 ms a step)."""
        return self._route_then_run(x, gather=True)

    def _route_then_run(self, x: torch.Tensor, gather: bool) -> torch.Tensor:
        """Routes `x`, all-gathers the rows with their routing if `gather`,
        and runs the experts on that routing. Both ways read the parameters
        in one order, so the traces with and without split streams share
        their compiled buckets (`shape_variants`)."""
        global _gathered_routing
        moe = self.moe
        experts = moe.experts.routed_experts
        logits, _ = moe.gate(x)
        weights, ids = experts.custom_routing_function(
            hidden_states=x,
            gating_output=logits,
            topk=experts.top_k,
            renormalize=experts.renormalize,
        )
        # With `latent_rows`, the rows the split streams gather in steps of
        # `_LATENT_MIN_TOKENS` or more are the experts' latent inputs
        # (`__init__`). The rings save less with fewer rows, while reading
        # the shared expert's full weights costs the same: in 1,024-token
        # decode steps at c96 on a v6e-8 the rings saved 0.24 ms of a forward
        # and the shared expert took 0.37 ms more.
        latent = (
            gather
            and self.latent_rows
            and x.shape[0] * seqpar.ranks() >= _LATENT_MIN_TOKENS
        )
        rows = x
        if latent:
            assert moe.routed_expert_down_proj is not None
            projected = moe.routed_expert_down_proj(x)
            rows = projected[0] if isinstance(projected, tuple) else projected
        if gather:
            k = ids.shape[1]
            pad = ids.new_zeros(ids.shape[0], _ROUTING_WIDTH - 2 * k, dtype=torch.int32)
            bits = weights.to(torch.float32).view(torch.int32)
            routing = torch.cat([ids.to(torch.int32), bits, pad], dim=1)
            rows, routing = seqpar.gather_with(rows, routing)
            ids = routing[:, :k].contiguous()
            weights = routing[:, k : 2 * k].contiguous().view(torch.float32)
        _gathered_routing = (weights, ids)
        try:
            # The experts route with `_route_with_kernel`, which returns this
            # routing without reading the logits.
            unread = logits.new_empty(rows.shape[0], logits.shape[1])
            if latent:
                # A `shared_experts_input` tells the runner its input is
                # projected already; it has no shared experts to give it to.
                out = moe.experts(
                    hidden_states=rows, router_logits=unread, shared_experts_input=rows
                )
            else:
                out = moe.experts(hidden_states=rows, router_logits=unread)
        finally:
            _gathered_routing = None
        out = out.view(rows.shape[0], -1)
        if not self.latent_rows:
            return combine_latent_moe(moe, rows, out)
        if not latent:
            # The shared expert on the TP slices, from both weight sets.
            return combine_latent_moe(
                moe, rows, out, self._shared(self._shared_slices_op, rows)
            )
        return self._combine_own_rows(x, out)

    def _shared(self, op: Any, x: torch.Tensor) -> torch.Tensor:
        """The shared expert by `op`, which reads both weight sets."""
        mlp = self.moe.shared_experts
        assert isinstance(mlp, FlashGatedMLP)
        return op(
            x,
            mlp.gate_up_proj.weight,
            mlp.down_proj.weight,
            self.shared_gate_up_full,
            self.shared_down_full,
        )

    def _combine_own_rows(self, x: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """This rank's rows of the layer output in a split-stream step: the
        experts' latent partial sums reduce-scattered, then the up projection
        of the rank's rows `x` plus the shared expert on them, run on its full
        weights. The up projection is linear and bias-free, so projecting the
        sum equals summing the projections that `combine_latent_moe`
        reduces, up to rounding. Reads the parameters in its order."""
        up_proj = self.moe.routed_expert_up_proj
        assert up_proj is not None
        own = seqpar.reduce(latent)
        shared = self._shared(self._shared_full_op, x)
        method = up_proj.quant_method
        if (
            isinstance(method, DenseMatmulLinearMethod)
            and method.out_dtype == shared.dtype
        ):
            return method.apply_with_addend(up_proj, own, shared)
        return up_proj(own)[0] + shared


class FlashDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        config: HYV4FlashTextConfig,
        layer_idx: int,
        engram_index: int | None,
        engram: FlashEngram | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        skipped = _skipped_modules(vllm_config)
        quant_config = vllm_config.quant_config
        # Dense linears: FP8 only where the MXU multiplies FP8 (see
        # `dense_fp8_supported`); the routed experts keep FP8 either way.
        dense_quant = quant_config if dense_fp8_supported() else None
        quant_for = functools.partial(quant_or_none, dense_quant, skipped)
        self.engram_index = engram_index
        self.engram_layer = engram
        self.hc_attn_layer = HCLayer(config)
        self.hc_mlp_layer = HCLayer(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = HyFlashAttention(
            vllm_config, config, layer_idx, quant_for, f"{prefix}.self_attn"
        )
        if config.mlp_layer_types[layer_idx] == "dense":
            self.mlp: DenseFeedForward | FlashMoE = DenseFeedForward(
                config, quant_for, f"{prefix}.mlp"
            )
        else:
            self.mlp = FlashMoE(config, quant_config, quant_for, f"{prefix}.mlp")

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        engram: EngramRows,
        pending: Pending | None,
        after_attention: Callable[[torch.Tensor], None] | None = None,
    ) -> tuple[torch.Tensor, Pending]:
        """One layer on the streams `[T, hc * d]` (the first layer gets the
        one embedding stream `[T, d]`, which its MLP's iHC mix writes out as
        the `hc` streams).

        `pending` is the previous layer's MLP output, before its RMSNorm, with
        its post gates; this layer's is returned the same way, so the norm and
        the addition fuse into the next iHC mix. `after_attention` gets the
        attention's output as soon as it exists.

        With split streams (`sequence_parallel`), `hidden`, the block outputs
        and the post gates hold this rank's tokens only.
        """
        if self.engram_layer is not None:
            # Engram layers follow layer 0, so a block output is pending.
            assert pending is not None and self.engram_index is not None
            out, post, out_norm = pending
            rows, live = engram
            parts = rows[self.engram_index]
            hidden = self.engram_layer(
                hidden,
                (out, post, out_norm),
                parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1),
                live,
            )
            pending = None
        hidden, x, post = self.hc_attn_layer.mix(hidden, self.input_layernorm, pending)
        x = self.self_attn(positions, seqpar.gather(x), normalize=False)
        if after_attention is not None:
            after_attention(x)
        hidden, x, post = self.hc_mlp_layer.mix(
            hidden,
            self.post_attention_layernorm,
            (x, post, self.self_attn.output_norm),
        )
        if seqpar.active() and getattr(self.mlp, "routes_rows", False):
            out = self.mlp.forward_rows(x)
        else:
            out = self.mlp(seqpar.gather(x), normalize=False)
        return hidden, (out, post, self.mlp.output_norm)


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": 0, "inputs_embeds": 0}
)
class HYV4FlashModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _text_config(vllm_config)
        self.config = config
        self.prefix = prefix
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        # The embedding kernel gathers this chip's rows, zero for the other
        # chips' tokens, ahead of the all-reduce. Its vocabulary bounds are
        # data, not constants, so every chip compiles the same program.
        self.fused_embedding = gathers_with_kernel(self.embed_tokens)
        if self.fused_embedding:
            shard = self.embed_tokens.shard_indices
            bounds = (shard.org_vocab_start_index, shard.org_vocab_end_index)
            self.register_buffer(
                "vocab_bounds",
                torch.tensor(bounds, dtype=torch.int32),
                persistent=False,
            )
            self._embed_op = vocab_embedding_op()
        self.hasher = EngramHasher(config)
        max_tokens = max(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.scheduler_config.max_num_seqs,
        )
        # One host tile count for every head table (`HostEngramTable.load`).
        tiles = num_tiles(max((max(s) for s in self.hasher.sizes), default=0))
        # engram_layer_ids are 1-based; the Engram runs before that layer.
        engram_layers = {
            layer_id - 1: index
            for index, layer_id in enumerate(config.engram_layer_ids or ())
        }
        layers = []
        for idx in range(config.num_hidden_layers):
            engram = None
            index = engram_layers.get(idx)
            if index is not None:
                engram = FlashEngram(
                    config,
                    self.hasher.sizes[index],
                    f"{prefix}.layers.{idx}.engram_layer",
                    tiles,
                )
            layers.append(
                FlashDecoderLayer(
                    vllm_config,
                    config,
                    idx,
                    index,
                    engram,
                    prefix=f"{prefix}.layers.{idx}",
                )
            )
        self.layers = nn.ModuleList(layers)
        # The token the DFly drafter writes for the drafts it skips
        # (`dfly_proposer.py`), or None; set before the first compile.
        self.skipped_draft_token_id: int | None = None
        self._verify_q_len = static_verify_q_len(vllm_config)
        # The Engram layers whose table rows `forward` reads from each layer,
        # with their local heads. Steps that read on the TensorCore take the
        # same parts, though in xprof traces on a v6e XLA places those reads
        # itself: every trace must read the tables in one order
        # (`compilation/shape_variants.py`).
        self._engram_gathers: dict[
            GatherStart, list[tuple[FlashDecoderLayer, slice]]
        ] = {}
        compacting = compact_runs(None) > 0
        barriers = [
            idx
            for idx, layer in enumerate(layers)
            if compacting and layer.self_attn.compressed_indexer is not None
        ]
        for idx, layer in enumerate(layers):
            if layer.engram_layer is not None:
                heads = layer.engram_layer.table.num_local_heads
                for start, part in engram_gather_parts(idx, barriers, heads):
                    self._engram_gathers.setdefault(start, []).append((layer, part))
        # Engram hash inputs, filled by the runner hook (`hooks.py`) before
        # each forward in one host-to-device copy (`EngramStaging`).
        block = engram_hash_kernel.BLOCK
        self.engram_staging = engram_hash_kernel.EngramStaging(
            max_tokens=-(-max_tokens // block) * block,
            max_reqs=vllm_config.scheduler_config.max_num_seqs,
            orders=self.hasher.max_ngram - 1,
        )
        self.register_buffer(
            "engram_inputs",
            torch.zeros(self.engram_staging.size, dtype=torch.int32),
            persistent=False,
        )
        served = settings.from_config(vllm_config)
        # Whether steps split the iHC streams over the TP ranks
        # (`sequence_parallel.enabled`).
        self.sequence_parallel = served.sequence_parallel
        # `Settings.dfly_tree`: the KV page copies of second-path steps,
        # applied before the first layer (`tree.copy_tree_pages`).
        self.register_buffer(
            "tree_pages",
            torch.zeros(8, dtype=torch.int32) if served.dfly_tree else None,
            persistent=False,
        )
        # The layers whose MLA caches the DFly drafter's layers share.
        self.tree_shared: tuple[int, ...] = ()
        # The local heads of every Engram layer, in order: the hash kernel's
        # columns.
        engrams = sorted(
            (
                (layer.engram_index, layer.engram_layer)
                for layer in layers
                if layer.engram_layer is not None
            ),
            key=lambda pair: cast(int, pair[0]),
        )
        columns, primes, head_orders = [], [], []
        self._engram_heads: list[int] = []
        for which, engram in engrams:
            table = cast(FlashEngram, engram).table
            self._engram_heads.append(table.num_local_heads)
            columns += [cast(int, which)] * table.num_local_heads
            primes += table.primes
            head_orders += table.orders
        self._engram_head_params = engram_hash_kernel.head_params(primes, head_orders)
        # `pack_term_table` of the hasher's terms and the heads' parameters,
        # set once the token map loads.
        self.register_buffer(
            "engram_term_table",
            torch.zeros(
                (config.vocab_size + 1, engram_hash_kernel.LANES), dtype=torch.int32
            ),
            persistent=False,
        )
        self.register_buffer(
            "engram_heads",
            torch.zeros(self._engram_head_params.shape, dtype=torch.int32),
            persistent=False,
        )
        self._engram_hash = engram_ops.hash_op(
            self.engram_staging,
            tuple(columns),
            len(self.hasher.layer_ids),
            self.hasher.pad_token_id,
        )
        self.hc_head = HCHead(config)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self._head_op = hc_op(config, add=True)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        embed = self.embed_tokens
        if not self.fused_embedding:
            return embed(input_ids)
        out = self._embed_op(input_ids.to(torch.int32), embed.weight, self.vocab_bounds)
        if embed.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    @staticmethod
    def _read_engram_rows(
        engram_rows: list[torch.Tensor],
        live: torch.Tensor,
        rows: list[list[torch.Tensor]],
        targets: Iterable[tuple[FlashDecoderLayer, slice]],
        after: torch.Tensor | None,
    ) -> None:
        """Start the table-row reads of the `targets`' Engram layers' heads
        after `after` (None: once the rows are hashed), adding them to `rows`
        in Engram order."""
        for target, heads in targets:
            which = cast(int, target.engram_index)
            if heads.start == 0:
                assert which == len(rows), (which, len(rows))
                rows.append([])
            engram = cast(FlashEngram, target.engram_layer)
            rows[which].append(
                engram.gather(engram_rows[which], live, after=after, heads=heads)
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.tree_pages is not None:
            copy_tree_pages(self.tree_pages[:4], self.paged_caches(shared=False))
            copy_tree_pages(self.tree_pages[4:], self.paged_caches(shared=True))
            self.tree_pages.zero_()
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        # The iHC streams start as `hc_mult` copies of the embeddings; the
        # first layer's iHC kernels read the one stream for all of them.
        num_tokens = positions.shape[0]
        if input_ids is not None:
            # One size for both inputs: the shape-variant traces then read
            # the same inputs (`compilation/shape_variants.py`).
            torch._check(input_ids.shape[0] == num_tokens)
        split = seqpar.enabled(
            self.sequence_parallel, num_tokens, self.config.hidden_size
        )
        engram_rows, live = self._engram_inputs(input_ids, num_tokens)
        rows: list[list[torch.Tensor]] = []
        gathers = self._engram_gathers
        pending = None
        skipped = self._skipped_draft_rows(input_ids, num_tokens)
        with seqpar.rows(split), token_padding.extra_padding(skipped):
            # Split streams start as this rank's rows of the embeddings.
            hidden = seqpar.take(inputs_embeds)
            for index, layer in enumerate(self.layers):
                # The table rows of the Engram layers `ENGRAM_GATHER_AHEAD`
                # layers on, from this layer's input (the first layer's: once
                # hashed) or its attention's output. In xprof traces on a v6e,
                # their copies on the SparseCores overlap the layers between.
                read = functools.partial(
                    self._read_engram_rows, engram_rows, live, rows
                )
                read(gathers.get((index, False), ()), hidden if index else None)
                later = gathers.get((index, True))
                hidden, pending = layer(
                    positions,
                    hidden,
                    (rows, live),
                    pending,
                    None if later is None else functools.partial(read, later),
                )
        assert pending is not None
        out, post, out_norm = pending
        head = self.hc_head
        # The last block's output added to the streams, `HCHead` and the final
        # norm in one iHC kernel call; its streams and post gates go unused.
        stacks, indices = stacked_entries(
            hidden.device,
            (head, "hc_head_scale"),
            (head, "hc_head_base"),
            (self.norm, "weight"),
            (out_norm, "weight"),
        )
        *stacks, out_weight = stacks
        _, x, _ = self._head_op(
            hidden, out, post, out_weight, head.hc_head_fn, *stacks, indices
        )
        with seqpar.rows(split):
            return seqpar.gather(x)

    def paged_caches(self, shared: bool | None = None) -> list[torch.Tensor]:
        """Every layer's MLA caches and IndexPool caches, whose leading axis
        is the KV page; none before they are bound (the memory probe). With
        `shared`, only the MLA caches of the `tree_shared` layers, or only
        the rest."""
        caches: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            attn = cast(FlashDecoderLayer, layer).self_attn
            _, _, kv_cache, _ = get_attention_context(attn.mla_attn.layer_name)
            indexer = attn.compressed_indexer
            if isinstance(kv_cache, torch.Tensor) or (
                indexer is not None and indexer.tail_cache is None
            ):
                return []
            if shared is None or shared == (index in self.tree_shared):
                caches.extend(kv_cache)
            if indexer is not None and not shared:
                caches.extend([indexer.tail_cache, indexer.pool_cache])
        return caches

    def _skipped_draft_rows(
        self, input_ids: torch.Tensor | None, num_tokens: int
    ) -> torch.Tensor | None:
        """`[T]` bool: the drafts of the static verify windows that the
        drafter skipped (`skipped_draft_token_id`), or None. A window's first
        token, and every prompt or decode token, never counts: the sampler
        reads no draft from the first skipped one on, so their rows' outputs
        go unread and the MoE can leave them out."""
        skipped = self.skipped_draft_token_id
        if skipped is None or self._verify_q_len is None or input_ids is None:
            return None
        attn = cast(FlashDecoderLayer, self.layers[0]).self_attn
        md, _, _, _ = get_attention_context(attn.mla_attn.layer_name)
        if md is None:
            return None
        # A gather: an index taken from a tensor would be a host value.
        bounds = md.query_start_loc.index_select(0, md.request_distribution[:2])
        start, end = bounds[0], bounds[1]
        # The windows' length: the verify segment's tokens over its windows.
        windows = (md.request_distribution[1] - md.request_distribution[0]).clamp(min=1)
        q_len = ((end - start) // windows).clamp(min=1)
        row = torch.arange(num_tokens, dtype=torch.int32, device=input_ids.device)
        draft = (row >= start) & (row < end) & ((row - start) % q_len != 0)
        return draft & (input_ids[:num_tokens] == skipped)

    def _engram_inputs(
        self, input_ids: torch.Tensor | None, num_tokens: int
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Each Engram layer's `[T, local_heads]` table rows of the chunk's
        tokens and the live tokens `[T]`, from one hash kernel.

        Every id is read on the device: under async scheduling the previous
        step's tokens are still in flight when the host stages the inputs.
        """
        if input_ids is None:
            raise NotImplementedError("Hy4-Flash Engram needs the input ids")
        out = self._engram_hash(
            self.engram_inputs,
            input_ids.to(torch.int32),
            self.engram_term_table,
            self.engram_heads,
        )[:, :num_tokens]
        rows = []
        start = 0
        for count in self._engram_heads:
            rows.append(out[start : start + count].T)
            start += count
        return rows, out[start] != 0

    def engram_layers(self) -> list[FlashEngram]:
        return [
            cast(FlashEngram, layer.engram_layer)
            for layer in self.layers
            if layer.engram_layer is not None
        ]

    def indexers(self) -> list[Any]:
        return [
            layer.self_attn.compressed_indexer
            for layer in self.layers
            if layer.self_attn.compressed_indexer is not None
        ]


class StreamedLogitsMethod(UnquantizedEmbeddingMethod):
    """vLLM's unquantized lm_head method with the logits as one Pallas kernel
    that streams the `[vocab, hidden]` weight shard through VMEM."""

    def __init__(self) -> None:
        super().__init__()
        self._op = streamed_matmul_op()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert bias is None and x.dim() == 2, (bias is None, x.shape)
        return self._op(x, layer.weight)


def use_streamed_logits(head: nn.Module) -> bool:
    """Computes a bias-free bf16 lm_head that has vLLM's plain unquantized
    method with the streamed matmul kernel. Returns whether it does."""
    if not (
        type(getattr(head, "quant_method", None)) is UnquantizedEmbeddingMethod
        and getattr(head, "bias", None) is None
        and head.weight.dtype == torch.bfloat16
    ):
        return False
    # pyrefly: ignore[bad-assignment]
    head.quant_method = StreamedLogitsMethod()
    return True


class HYV4FlashForCausalLM(nn.Module):
    """Hy4-Flash causal LM (text only) on TPU."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = _text_config(vllm_config)
        self.config = config
        self.vllm_config = vllm_config
        self.model = HYV4FlashModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        use_streamed_logits(self.lm_head)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert intermediate_tensors is None, "Hy4-Flash on TPU rejects PP"
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        config = self.config
        params = dict(self.named_parameters())
        expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=config.n_routed_experts,
        )
        expert_lookup = {
            weight_name: (param_name, expert_id, shard_id)
            for param_name, weight_name, expert_id, shard_id in expert_mapping
        }
        stacked = (
            (".mlp.mlp.gate_up_proj.", ".mlp.gate_proj.", 0),
            (".mlp.mlp.gate_up_proj.", ".mlp.up_proj.", 1),
            (".shared_experts.gate_up_proj.", ".shared_experts.gate_proj.", 0),
            (".shared_experts.gate_up_proj.", ".shared_experts.up_proj.", 1),
        )
        loaded: set[str] = set()
        layers = self.model.layers
        # Shared-expert weights of layers that keep them whole
        # (`FlashMoE.latent_rows`), until a layer has all three.
        shared_parts: dict[int, dict[str, torch.Tensor]] = {}
        # FP8 dense weights whose parameter is bf16 wait for their block
        # scales (either may come first).
        pending: dict[str, dict[str, torch.Tensor]] = {}
        quant = _fp8_config(self.vllm_config)
        block_size = None
        if quant is not None and quant.weight_block_size is not None:
            block_out, block_in = quant.weight_block_size
            block_size = (block_out, block_in)
        for name, value in self._dequantized(weights, params, pending, block_size):
            if name.startswith(_SKIPPED_PREFIXES):
                continue
            match = _LAYER.match(name)
            if match and int(match.group(1)) >= len(layers):
                # A checkpoint layer past `num_hidden_layers` (a truncated
                # debug model).
                continue
            if ".engram_layer." in name:
                head, _, leaf = name.partition(".engram_layer.")
                layer = layers[int(head.rsplit(".", 1)[1])]
                if leaf == "lookup_table":
                    hasher = self.model.hasher
                    hasher.load_lookup(value.numpy())
                    terms = np.concatenate(
                        [hasher.token_terms()[None], hasher.older_terms()]
                    )
                    table = engram_hash_kernel.pack_term_table(
                        terms, hasher.pad_token_id
                    )
                    self.model.engram_term_table.copy_(torch.from_numpy(table))
                    self.model.engram_heads.copy_(
                        torch.from_numpy(self.model._engram_head_params)
                    )
                elif layer.engram_layer.load_weight(leaf, value):
                    loaded.add(f"{head}.engram_layer.{leaf}")
                continue
            if ".mlp.experts." in name:
                self._load_packed_experts(name, value, params, expert_lookup, loaded)
                continue
            name = name.replace(".mlp.shared_experts.", ".mlp.moe.shared_experts.")
            name = name.replace(".mlp.gate.", ".mlp.moe.gate.")
            name = name.replace(".mlp.routed_expert_", ".mlp.moe.routed_expert_")
            self._load_full_shared(name, value, shared_parts, loaded)
            for param_name, weight_name, shard in stacked:
                dense = weight_name in (".mlp.gate_proj.", ".mlp.up_proj.")
                if weight_name in name and (not dense or ".layers.0." in name):
                    candidate = name.replace(weight_name, param_name)
                    if candidate in params:
                        param = params[candidate]
                        cast(Any, param).weight_loader(param, value, shard)
                        loaded.add(candidate)
                        break
            else:
                if ".mlp.down_proj." in name and ".mlp.moe." not in name:
                    name = name.replace(".mlp.down_proj.", ".mlp.mlp.down_proj.")
                if name not in params:
                    raise ValueError(f"Unknown Hy4-Flash weight {name}")
                param = params[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, value)
                loaded.add(name)
        if pending:
            raise ValueError(f"FP8 weights without scales: {sorted(pending)}")
        if shared_parts:
            raise ValueError(
                f"Incomplete shared experts in layers {sorted(shared_parts)}"
            )
        missing = [
            layer.engram_layer.prefix
            for layer in layers
            if layer.engram_layer is not None and not layer.engram_layer.loaded
        ]
        if missing or not self.model.hasher.ready:
            raise ValueError(f"Missing Engram tables or token map: {missing}")
        # Engram host tables are buffers; report the parameters.
        for layer in layers:
            if layer.engram_layer is not None:
                layer.engram_layer.densify()
                for pname, _ in layer.engram_layer.named_parameters():
                    loaded.add(f"{layer.engram_layer.prefix}.{pname}")
        return loaded

    def _load_full_shared(
        self,
        name: str,
        value: torch.Tensor,
        parts: dict[int, dict[str, torch.Tensor]],
        loaded: set[str],
    ) -> None:
        """Also keep a shared-expert weight whole for a layer with
        `latent_rows`: the gate and up rows (`[out, in]`, as the checkpoint
        stores them) stacked in `shared_gate_up_full`, and the down
        projection transposed to `[in, out]` in `shared_down_full`, the
        layouts of the TP slices that the SwiGLU kernel reads."""
        match = _SHARED_WEIGHT.fullmatch(name)
        if match is None:
            return
        index = int(match.group(1))
        mlp = self.model.layers[index].mlp
        if not getattr(mlp, "latent_rows", False):
            return
        layer_parts = parts.setdefault(index, {})
        layer_parts[match.group(2)] = value
        if len(layer_parts) < 3:
            return
        del parts[index]
        gate_up = torch.cat([layer_parts["gate"], layer_parts["up"]], dim=0)
        down = layer_parts["down"].t().contiguous()
        for param, full in (
            (mlp.shared_gate_up_full, gate_up),
            (mlp.shared_down_full, down),
        ):
            assert param.shape == full.shape, (param.shape, full.shape)
            param.data.copy_(full.to(param.dtype))
        loaded.add(f"model.layers.{index}.mlp.shared_gate_up_full")
        loaded.add(f"model.layers.{index}.mlp.shared_down_full")

    @staticmethod
    def _dequantized(
        weights: Iterable[tuple[str, torch.Tensor]],
        params: dict[str, nn.Parameter],
        pending: dict[str, dict[str, torch.Tensor]],
        block_size: tuple[int, int] | None,
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Pass `weights` through, pairing each dense FP8 weight that loads
        into a bf16 parameter with its `weight_scale_inv` and yielding the
        dequantized weight."""
        for name, value in weights:
            base, _, leaf = name.rpartition(".")
            param = params.get(f"{base}.weight")
            dequantize = (
                ".mlp.experts." not in name
                and leaf in ("weight", "weight_scale_inv")
                and param is not None
                and param.dtype == torch.bfloat16
                and (leaf == "weight_scale_inv" or value.dtype == torch.float8_e4m3fn)
            )
            if not dequantize:
                yield name, value
                continue
            if block_size is None:
                raise NotImplementedError(
                    f"Hy4-Flash on TPU loads FP8 dense weights ({name}) as bf16 "
                    "on chips without an FP8 MXU, which needs block scales: the "
                    "checkpoint's quantization_config has no weight_block_size"
                )
            parts = pending.setdefault(base, {})
            parts[leaf] = value
            if len(parts) == 2:
                del pending[base]
                yield (
                    f"{base}.weight",
                    dequantize_block_fp8(
                        parts["weight"], parts["weight_scale_inv"], block_size
                    ),
                )

    @staticmethod
    def _load_packed_experts(
        name: str,
        value: torch.Tensor,
        params: dict[str, nn.Parameter],
        expert_lookup: dict[str, tuple[str, int, str]],
        loaded: set[str],
    ) -> None:
        """`experts.gate_up_proj[_scale_inv]` `[E, 2I, H]` and
        `experts.down_proj[_scale_inv]` `[E, H, I]` -> per-expert loads."""
        prefix, _, leaf = name.partition(".mlp.experts.")
        prefix = f"{prefix}.mlp.moe."
        if leaf.startswith("gate_up_proj"):
            projections = ("gate_proj", "up_proj")
        elif leaf.startswith("down_proj"):
            projections = ("down_proj",)
        else:
            raise ValueError(f"Unknown Hy4-Flash expert weight {name}")
        suffix = "weight_scale_inv" if leaf.endswith("_scale_inv") else "weight"
        for expert in range(value.shape[0]):
            pieces = value[expert].chunk(len(projections), dim=-2)
            for projection, piece in zip(projections, pieces):
                param_prefix, expert_id, shard = expert_lookup[
                    f"experts.{expert}.{projection}."
                ]
                target = f"{prefix}{param_prefix}{suffix}"
                param = params[target]
                cast(Any, param).weight_loader(
                    param, piece, target, shard_id=shard, expert_id=expert_id
                )
                loaded.add(target)
