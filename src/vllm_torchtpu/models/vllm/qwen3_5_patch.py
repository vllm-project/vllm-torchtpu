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
"""Qwen3.5 MoE: overlap the attention TP all-reduce with MoE routing.

Upstream all-reduces the attention output, then every rank runs the
post-attention norm, the router gate, and the experts on all tokens. Here a
layer reduce-scatters ``attn_partial + residual / tp``, runs the norm and the
router gate on its token shard, all-gathers the normed tokens and the logits,
and adds its attention partial sum to its MoE partial sum so the MoE
all-reduce also completes the attention reduction. The layer returns the
pre-attention residual, so the next fused add+norm sees ``moe + attn +
residual``, the upstream stream.

When ``TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER`` is enabled, each layer replaces
the post-MoE all-reduce with a reduce-scatter so the residual stream stays
sharded across consecutive overlapped layers, all-gathers normed activations in
per-row ``float8_e4m3fn`` with ``float32`` scales before attention (layers 1+)
and MoE, and all-gathers the final output stream once at ``Qwen3_5Model.forward``
exit.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import _check as torch_check
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5Model

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.collectives import quantized_all_gather_fp8
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    _ACTIVE_SHARED_PREQUANT,
    ATTN_OUT_FENCE_OP_ATTR,
    SHARED_EXPERT_PREQUANT_ATTR,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.qwen3_next_patch import all_gather_sharded_stream

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)

_orig_init = Qwen3_5DecoderLayer.__init__
_orig_model_init = Qwen3_5Model.__init__
_orig_model_forward = Qwen3_5Model.forward
_subgroup_rs_op: Any = None
_subgroup_rs_attn_op: Any = None
_subgroup_rs_moe_op: Any = None
_subgroup_rs_prequant_op: Any = None
_subgroup_rs_prequant_mode: str = ""
_subgroup_rs_prequant_scope: str = "all"
_subgroup_rs_prefill_cond_op: Any = None
_subgroup_rs_prefill_cond_scope: str = "all"
_subgroup_rs_shdn_sg1_op: Any = None
_subgroup_rs_shdn_sg0_op: Any = None
_subgroup_rs_divisor: int = 8
_subgroup_rs_min_tokens: int = 0


def set_subgroup_rs_op(
    op: Any,
    *,
    divisor: int = 8,
    min_tokens: int = 0,
    attn_op: Any = None,
    moe_op: Any = None,
) -> None:
    """Install the prebuilt subgroup RS op(s) after process groups init."""
    global _subgroup_rs_op, _subgroup_rs_attn_op, _subgroup_rs_moe_op
    global _subgroup_rs_divisor, _subgroup_rs_min_tokens
    _subgroup_rs_op = op
    _subgroup_rs_attn_op = op if attn_op is None else attn_op
    _subgroup_rs_moe_op = op if moe_op is None else moe_op
    _subgroup_rs_divisor = divisor
    _subgroup_rs_min_tokens = min_tokens


def set_subgroup_rs_shared_down_ops(op_sg1: Any, op_sg0: Any) -> None:
    """Install prebuilt RS3D+shared_down ops (with and without expert_gate)."""
    global _subgroup_rs_shdn_sg1_op, _subgroup_rs_shdn_sg0_op
    _subgroup_rs_shdn_sg1_op = op_sg1
    _subgroup_rs_shdn_sg0_op = op_sg0


def set_subgroup_rs_prequant_op(op: Any, *, mode: str = "", scope: str = "all") -> None:
    """Install opt-in pre-quantized HBM-input RS3D op."""
    global _subgroup_rs_prequant_op, _subgroup_rs_prequant_mode
    global _subgroup_rs_prequant_scope
    _subgroup_rs_prequant_op = op
    _subgroup_rs_prequant_mode = str(mode or "").strip().lower()
    _subgroup_rs_prequant_scope = str(scope or "all").strip().lower()


def set_subgroup_rs_prefill_cond_op(op: Any, *, scope: str = "all") -> None:
    """Install opt-in pure-prefill guarded RS3D op."""
    global _subgroup_rs_prefill_cond_op, _subgroup_rs_prefill_cond_scope
    _subgroup_rs_prefill_cond_op = op
    _subgroup_rs_prefill_cond_scope = str(scope or "all").strip().lower()


def _get_pure_prefill_dist_tensor() -> torch.Tensor | None:
    """Return on-device (3,) int32 distribution whose [0] counts decode+verify."""
    from vllm.forward_context import get_forward_context

    try:
        attn_meta = get_forward_context().attn_metadata
    except AssertionError:
        return None
    if attn_meta is None:
        return None
    metas = attn_meta.values() if isinstance(attn_meta, dict) else (attn_meta,)
    fallback = None
    for md in metas:
        if md is None:
            continue
        mamba_dist = getattr(md, "mamba_request_distribution", None)
        if mamba_dist is not None:
            return mamba_dist
        if fallback is None:
            fallback = getattr(md, "request_distribution", None)
    return fallback


def _quant_for_rs3d_prequant(
    x: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "int8_col_bf16":
        _, h = x.shape
        amax = x.abs().amax(dim=0, keepdim=True)
        s_bf16 = torch.clamp(amax * (1.0 / 127.0), min=1e-6).to(torch.bfloat16)
        q = torch.clamp(torch.round(x * (1.0 / s_bf16)), min=-127.0, max=127.0).to(
            torch.int8
        )
        s_8h = s_bf16.expand(8, h).contiguous()
        return q, s_8h
    if mode == "row_bf16":
        amax = x.abs().amax(dim=-1, keepdim=True)
        s = torch.clamp(amax * (1.0 / 448.0), min=1e-6).to(torch.bfloat16)
        q = torch.clamp(x * (1.0 / s), min=-448.0, max=448.0).to(torch.float8_e4m3fn)
        return q, s.expand(-1, 128).contiguous()
    if mode == "int8_16sl_bf16":
        m, h = x.shape
        sl_w = h // 16
        qs = []
        ss = []
        for k in range(16):
            sl = x[:, k * sl_w : (k + 1) * sl_w]
            amax = sl.abs().amax(dim=-1, keepdim=True)
            s = torch.clamp(amax * (1.0 / 127.0), min=1e-6).to(torch.bfloat16)
            qs.append(
                torch.clamp(torch.round(sl * (1.0 / s)), min=-127.0, max=127.0).to(
                    torch.int8
                )
            )
            ss.append(s)
        q = torch.cat(qs, dim=-1)
        s_16 = torch.cat(ss, dim=-1)
        return q, s_16.repeat(1, 128 // 16).contiguous()
    m, h = x.shape
    n_blk = h // 128
    xb = x.view(m, n_blk, 128)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    if mode == "int8_e8m0_b128":
        e_fl = (amax.view(torch.int16).to(torch.int32) >> 7) & 0xFF
        s_exp = torch.clamp(e_fl, min=7, max=254) - 6
        inv_exp = 254 - s_exp
        s_bf16 = (s_exp << 7).to(torch.int16).view(torch.bfloat16)
        inv_s = (inv_exp << 7).to(torch.int16).view(torch.bfloat16)
    else:
        s_bf16 = torch.clamp(amax * (1.0 / 127.0), min=1e-6).to(torch.bfloat16)
        inv_s = 1.0 / s_bf16
    q = (
        torch.clamp(torch.round(xb * inv_s), min=-127.0, max=127.0)
        .to(torch.int8)
        .view(m, h)
    )
    s_2d = s_bf16.view(m, n_blk)
    return q, s_2d.repeat(1, 128 // n_blk).contiguous()


def _tp_reduce_scatter_shared_down(
    routed_out: torch.Tensor,
    shared_act: torch.Tensor,
    w_down: torch.Tensor,
    w_down_scale: torch.Tensor,
    sg_tok: torch.Tensor | None,
) -> torch.Tensor:
    if sg_tok is not None:
        assert _subgroup_rs_shdn_sg1_op is not None
        return _subgroup_rs_shdn_sg1_op(
            routed_out, shared_act, w_down, w_down_scale, sg_tok
        )
    assert _subgroup_rs_shdn_sg0_op is not None
    return _subgroup_rs_shdn_sg0_op(routed_out, shared_act, w_down, w_down_scale)


def _tp_reduce_scatter_dim0(x: torch.Tensor, *, callsite: str = "all") -> torch.Tensor:
    rs_op = (
        _subgroup_rs_attn_op
        if callsite == "attn"
        else (_subgroup_rs_moe_op if callsite == "moe" else _subgroup_rs_op)
    )
    if rs_op is None:
        rs_op = _subgroup_rs_op
    if (
        rs_op is not None
        and (
            not torch.compiler.is_compiling()
            or shape_variants.can_branch_on_token_count()
        )
        and x.shape[0] >= max(_subgroup_rs_divisor, _subgroup_rs_min_tokens)
        and x.shape[0] % _subgroup_rs_divisor == 0
    ):
        if (
            _subgroup_rs_prequant_op is not None
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[1] % 128 == 0
            and _subgroup_rs_prequant_scope in ("all", callsite)
            and (
                _subgroup_rs_prequant_mode == "row_bf16"
                or (
                    _subgroup_rs_prequant_mode == "int8_16sl_bf16"
                    and x.shape[1] % (16 * 128) == 0
                )
                or _subgroup_rs_prequant_mode == "int8_col_bf16"
                or (
                    _subgroup_rs_prequant_mode != "int8_16sl_bf16"
                    and (x.shape[1] // 128) <= 128
                    and 128 % (x.shape[1] // 128) == 0
                )
            )
        ):
            x_q, x_s = _quant_for_rs3d_prequant(x, _subgroup_rs_prequant_mode)
            return _subgroup_rs_prequant_op(x_q, x_s)
        if (
            _subgroup_rs_prefill_cond_op is not None
            and _subgroup_rs_prefill_cond_scope in ("all", callsite)
            and x.dtype == torch.bfloat16
            and x.ndim == 2
        ):
            from vllm.compilation import backends as vllm_compilation_backends

            if vllm_compilation_backends.model_tag == "backbone":
                req_dist = _get_pure_prefill_dist_tensor()
                if (
                    req_dist is not None
                    and req_dist.ndim == 1
                    and req_dist.shape[0] == 3
                    and req_dist.dtype == torch.int32
                    and req_dist.device == x.device
                ):
                    return _subgroup_rs_prefill_cond_op(x, req_dist)
        return rs_op(x)
    return tensor_model_parallel_reduce_scatter(x, 0)


_MIN_PER_CHIP_SIZE_MB = 8
# Strictly greater than dcp_comm._PACKED_A2A_MAX_TOKENS (512) so token-count
# guards (`> 512` vs `<= 512`) stay disjoint and never collapse `s == 512`.
_GATED_FP8_MIN_TOKENS = 512
_A2A_OVERLAP_MIN_TOKENS = 2048


def _overlap_min_tokens(hidden_size: int, tp_size: int, element_size: int) -> int:
    override = envs.TPU_ATTN_MOE_OVERLAP_MIN_TOKENS
    if override >= 0:
        if override <= _GATED_FP8_MIN_TOKENS:
            raise ValueError(
                "TPU_ATTN_MOE_OVERLAP_MIN_TOKENS must be > "
                f"{_GATED_FP8_MIN_TOKENS} to stay disjoint from packed A2A "
                f"decode buckets (got {override})"
            )
        return override
    if envs.TPU_SGRS_MODE.startswith("a2a_") or envs.TPU_SGRS_MODE == "pallas_3d_bf16":
        return _A2A_OVERLAP_MIN_TOKENS
    return (_MIN_PER_CHIP_SIZE_MB * 1024 * 1024 * tp_size) // (
        hidden_size * element_size
    )


def _is_sharded_residual_active(
    layer: Qwen3_5DecoderLayer,
    num_tokens: int,
) -> bool:
    """Return True when the sharded-residual FP8 overlap path is active."""
    layer_any: Any = layer
    return (
        layer_any.uses_sharded_residual
        and shape_variants.can_branch_on_token_count()
        and num_tokens >= layer_any.fp8_overlap_min_tokens
    )


def _configure_layer(layer: Qwen3_5DecoderLayer) -> None:
    mlp: Any = layer.mlp
    if mlp.tp_size <= 1:
        raise ValueError("TPU_ATTN_MOE_OVERLAP requires TP > 1")
    if layer.use_attn_reduce_scatter_for_moe:
        raise ValueError("TPU_ATTN_MOE_OVERLAP does not support sequence-parallel MoE")
    if mlp.replicate_shared_expert:
        # A replicated shared expert is added on every rank before the MoE
        # all-reduce; folding the attention rows into that all-reduce would
        # sum it tp times.
        raise ValueError(
            "TPU_ATTN_MOE_OVERLAP does not support replicate_shared_expert"
        )
    proj = (
        layer.linear_attn.out_proj
        if layer.layer_type == "linear_attention"
        else layer.self_attn.o_proj
    )
    proj.reduce_results = False
    # MoERunner recomputes router_logits from its own gate when one is set.
    experts: Any = mlp.experts
    experts.gate = None
    experts.moe_config.skip_final_all_reduce = True
    if envs.TPU_ROUTING_MOE_UNREDUCED:
        # prebuild_routing_moe receives inner routed_experts (MoERunner wraps it).
        routed = getattr(experts, "routed_experts", experts)
        routed._tpu_routing_moe_unreduced_overlap = True


def _prequantized_fp8_reject_reason(
    layer: Any, *, min_tokens: int, allow_attn_out_fence: bool = False
) -> str | None:
    """Return None when `layer` can consume `(x_q_u8, x_scale)` at M >= min_tokens.

    Do not inspect post-load attributes (`WEIGHT_FLIPPED_ATTR`,
    `KEEP_VLLM_LAYOUT_ATTR`, `weight.dtype`, `weight_scale.ndim`) here because
    this runs during model init before weights are loaded and quantized;
    `_apply_prequantized_fp8` enforces those checks at runtime.
    """
    quant_method = getattr(layer, "quant_method", None)
    if not isinstance(quant_method, VllmFp8LinearMethodTPU):
        return f"quant_method={type(quant_method).__name__}"
    if isinstance(layer, VocabParallelEmbedding):
        return "VocabParallelEmbedding"
    if getattr(layer, "bias", None) is not None:
        return "has_bias"
    if (
        not allow_attn_out_fence
        and getattr(layer, ATTN_OUT_FENCE_OP_ATTR, None) is not None
    ):
        return "has_attn_out_fence"
    w8a16_max = int(quant_method.w8a16_max_rows or 0)
    if w8a16_max >= min_tokens:
        return f"w8a16_max_rows={w8a16_max}>={min_tokens}"
    if quant_method.online_fp8:
        policy = quant_method.online_fp8_policy
        if policy is not None and policy.weight_scheme == "per_block":
            return "online_fp8_per_block"
        return None
    _, requant_dtype, requant_block_size, blockwise_kernel = (
        quant_method._linear_quant_config
    )
    if requant_dtype != torch.float8_e4m3fn:
        return f"requant_dtype={requant_dtype}"
    if requant_block_size is not None:
        return f"requant_block_size={requant_block_size}"
    if blockwise_kernel:
        return "blockwise_kernel"
    return None


def _resolve_attn_gate_fp8_enabled(
    layer: Qwen3_5DecoderLayer, *, min_tokens: int
) -> bool:
    if not envs.TPU_ATTN_GATE_FP8_QUANT or layer.layer_type != "full_attention":
        return False
    attn: Any = layer.self_attn
    return (
        bool(getattr(attn, "attn_output_gate", False))
        and not getattr(attn, "use_fused_output_gate", False)
        and bool(getattr(attn.o_proj, "input_is_parallel", False))
        and _prequantized_fp8_reject_reason(
            attn.o_proj, min_tokens=min_tokens, allow_attn_out_fence=True
        )
        is None
    )


def _resolve_overlap_attn_fp8_mode(
    layer: Qwen3_5DecoderLayer, *, min_tokens: int
) -> str | None:
    """Resolve direct prequantized FP8 input mode for overlapped attention."""
    if layer.layer_type == "linear_attention":
        attn: Any = layer.linear_attn
        if hasattr(attn, "in_proj_qkv"):
            return None
        if getattr(attn, "_pcp_streaming_configured", False):
            return None
        if (
            _prequantized_fp8_reject_reason(
                getattr(attn, "in_proj_qkvz", None), min_tokens=min_tokens
            )
            is not None
        ):
            return None
        if (
            _prequantized_fp8_reject_reason(
                getattr(attn, "in_proj_ba", None), min_tokens=min_tokens
            )
            is None
        ):
            return "fp8_only"
        return "fp8_and_bf16"
    if layer.layer_type == "full_attention" and (
        _prequantized_fp8_reject_reason(
            getattr(layer.self_attn, "qkv_proj", None), min_tokens=min_tokens
        )
        is None
    ):
        return "fp8_only"
    return None


def _apply_prequantized_fp8(
    layer: Any, x_q: torch.Tensor, x_scale: torch.Tensor
) -> torch.Tensor:
    w = layer.weight
    if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
        w = w.transpose(0, 1)
    elif not getattr(layer, WEIGHT_FLIPPED_ATTR, False):
        raise NotImplementedError(
            f"{layer.prefix}: pre-quantized FP8 requires (k, n) weights"
        )
    return fp8_linear_op.prequantized_fp8_matmul(x_q, x_scale, w, layer.weight_scale)


def _dequant_fp8_rows(
    rows_u8: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    from vllm_torchtpu.layers.core.quantization import (
        dequantize_tensor,  # noqa: PLC0415
    )

    return dequantize_tensor(
        rows_u8.view(torch.float8_e4m3fn), scales, axis=-1, out_dtype=out_dtype
    )


def _forward_linear_attn_prequantized(
    attn: Any,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    x_norm_bf16: torch.Tensor | None,
) -> torch.Tensor:
    mixed_qkvz = _apply_prequantized_fp8(attn.in_proj_qkvz, x_q, x_scale)
    if x_norm_bf16 is None:
        ba = _apply_prequantized_fp8(attn.in_proj_ba, x_q, x_scale)
    else:
        ba, _ = attn.in_proj_ba(x_norm_bf16)
    qkv_size = attn.tp_head_geometry.local_conv_dim(attn.head_k_dim, attn.head_v_dim)
    z_size = attn.value_dim // attn.tp_size
    mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
    z = z.reshape(z.size(0), -1, attn.head_v_dim)
    b, a = ba.chunk(2, dim=-1)
    return attn.forward_projected(mixed_qkv, z, b.contiguous(), a.contiguous())


def _forward_full_attn_output(
    attn: Any,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    *,
    fuse_attn_gate_fp8: bool = False,
) -> torch.Tensor:
    q, k, v, gate = attn._project_qkv_gate(qkv, positions)
    attn_output = attn.attn(q, k, v)
    if gate is not None:
        attn_gate_fn = getattr(fp8_linear_op, "attn_gate_fp8_quant", None)
        if (
            fuse_attn_gate_fp8
            and attn_gate_fn is not None
            and attn_output.ndim == 2
            and attn_output.dtype == torch.bfloat16
            and gate.dtype == torch.bfloat16
            and gate.ndim == 2
            and gate.shape[-1] == attn_output.shape[-1]
            and (torch.compiler.is_compiling() or gate.shape[0] == attn_output.shape[0])
            and shape_variants.can_branch_on_token_count()
            and positions.shape[-1] > _GATED_FP8_MIN_TOKENS
        ):
            fence = getattr(attn.o_proj, ATTN_OUT_FENCE_OP_ATTR, None)
            if fence is not None:
                attn_output = fence(attn_output)
            x_q, x_scale = attn_gate_fn(attn_output, gate)
            out = _apply_prequantized_fp8(attn.o_proj, x_q, x_scale)
            if (
                getattr(attn.o_proj, "reduce_results", False)
                and getattr(attn.o_proj, "tp_size", 1) > 1
            ):
                out = tensor_model_parallel_all_reduce(out)
            return out
        attn_output = attn_output * torch.sigmoid(gate)
    output, _ = attn.o_proj(attn_output)
    return output


def _forward_full_attn_prequantized(
    attn: Any,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    positions: torch.Tensor,
    *,
    fuse_attn_gate_fp8: bool = False,
) -> torch.Tensor:
    qkv = _apply_prequantized_fp8(attn.qkv_proj, x_q, x_scale)
    return _forward_full_attn_output(
        attn, qkv, positions, fuse_attn_gate_fp8=fuse_attn_gate_fp8
    )


def _patched_init(
    self: Qwen3_5DecoderLayer,
    vllm_config: Any,
    layer_type: str,
    prefix: str = "",
) -> None:
    _orig_init(self, vllm_config, layer_type, prefix=prefix)
    _configure_layer(self)
    if envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER:
        fp8_linear_op.register_fp8_linear_ops()
    if envs.TPU_ATTN_GATE_FP8_QUANT:
        fp8_linear_op.register_fp8_linear_ops()
        register_gated = getattr(fp8_linear_op, "register_gated_fp8_ops", None)
        if register_gated is not None:
            register_gated()
    # _patched_model_init enables this on backbone layers, whose
    # Qwen3_5Model.forward all-gathers the sharded output; MTP layers keep False.
    layer_any: Any = self
    layer_any.uses_sharded_residual = False
    layer_any.fp8_overlap_min_tokens = None
    layer_any._tpu_overlap_attn_fp8_mode = None
    layer_any._tpu_attn_gate_fp8 = False


def configure_sharded_residual_layers(
    layers: list[Any],
    vllm_config: VllmConfig,
    *,
    hidden_size: int,
) -> int | None:
    """Configure backbone or MTP decoder layers for sharded FP8 residual overlap."""
    if not layers:
        return None
    model_dtype = vllm_config.model_config.dtype
    if not isinstance(model_dtype, torch.dtype):
        msg = (
            "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER expects resolved torch.dtype "
            f"in vllm_config.model_config.dtype, got {model_dtype!r}"
        )
        raise TypeError(msg)
    tp_size: int = layers[0].mlp.tp_size
    min_tokens = _overlap_min_tokens(hidden_size, tp_size, model_dtype.itemsize)
    for layer in layers:
        layer.uses_sharded_residual = True
        layer.fp8_overlap_min_tokens = min_tokens
        attn_mode = _resolve_overlap_attn_fp8_mode(layer, min_tokens=min_tokens)
        attn_gate_fp8 = _resolve_attn_gate_fp8_enabled(
            layer, min_tokens=_GATED_FP8_MIN_TOKENS
        )
        layer._tpu_overlap_attn_fp8_mode = attn_mode
        layer._tpu_attn_gate_fp8 = attn_gate_fp8
        shared_prequant = False
        if envs.TPU_SHARED_EXPERT_PREQUANT_FP8:
            shared = getattr(
                getattr(layer.mlp, "experts", None), "shared_experts", None
            )
            shared_layer = None if shared is None else getattr(shared, "_layer", shared)
            shared_gu = (
                None
                if shared_layer is None
                else getattr(shared_layer, "gate_up_proj", None)
            )
            if (
                shared_gu is not None
                and _prequantized_fp8_reject_reason(shared_gu, min_tokens=min_tokens)
                is None
            ):
                setattr(shared_gu, SHARED_EXPERT_PREQUANT_ATTR, True)
                shared_prequant = True
        layer._tpu_shared_expert_prequant_fp8 = shared_prequant
        if getattr(layer, "layer_idx", -1) in (0, 1, 2, 3):
            if layer.layer_type == "linear_attention":
                attn_dbg: Any = layer.linear_attn
                qkvz_reason = _prequantized_fp8_reject_reason(
                    getattr(attn_dbg, "in_proj_qkvz", None),
                    min_tokens=min_tokens,
                )
                ba_reason = _prequantized_fp8_reject_reason(
                    getattr(attn_dbg, "in_proj_ba", None),
                    min_tokens=min_tokens,
                )
                reason = f"qkvz={qkvz_reason},ba={ba_reason}"
            else:
                qkv_reason = _prequantized_fp8_reject_reason(
                    getattr(layer.self_attn, "qkv_proj", None),
                    min_tokens=min_tokens,
                )
                o_reason = _prequantized_fp8_reject_reason(
                    getattr(layer.self_attn, "o_proj", None),
                    min_tokens=_GATED_FP8_MIN_TOKENS,
                    allow_attn_out_fence=True,
                )
                reason = f"qkv={qkv_reason},o={o_reason}"
            logger.info(
                "Qwen3.5 overlap FP8 AG layer %d (%s): attn_mode=%s, "
                "attn_gate_fp8=%s, shared_prequant=%s, checks=(%s).",
                getattr(layer, "layer_idx", -1),
                layer.layer_type,
                attn_mode,
                attn_gate_fp8,
                shared_prequant,
                reason,
            )
    return min_tokens


def _patched_model_init(
    self: Qwen3_5Model,
    *,
    vllm_config: VllmConfig,
    prefix: str = "",
) -> None:
    """Build the backbone and mark its layers for the sharded FP8 residual."""
    _orig_model_init(self, vllm_config=vllm_config, prefix=prefix)
    # Only backbone layers participate in Qwen3_5Model.forward's exit all-gather.
    layers: list[Any] = list(islice(self.layers, self.start_layer, self.end_layer))
    if layers:
        model_dtype = vllm_config.model_config.dtype
        min_tokens = configure_sharded_residual_layers(
            layers, vllm_config, hidden_size=self.config.hidden_size
        )
        assert min_tokens is not None and isinstance(model_dtype, torch.dtype)
        tp_size: int = layers[0].mlp.tp_size
        if envs.TPU_ATTN_MOE_OVERLAP_MIN_TOKENS >= 0:
            logger.info(
                "Qwen3.5 FP8 overlap all-gather is on for token buckets of at "
                "least %d tokens (TPU_ATTN_MOE_OVERLAP_MIN_TOKENS override, "
                "%s, TP%d).",
                min_tokens,
                str(model_dtype).removeprefix("torch."),
                tp_size,
            )
        elif (
            envs.TPU_SGRS_MODE.startswith("a2a_")
            or envs.TPU_SGRS_MODE == "pallas_3d_bf16"
        ):
            logger.info(
                "Qwen3.5 FP8 overlap all-gather is on for token buckets of at "
                "least %d tokens (TPU_SGRS_MODE=%s default, %s, TP%d).",
                min_tokens,
                envs.TPU_SGRS_MODE,
                str(model_dtype).removeprefix("torch."),
                tp_size,
            )
        else:
            logger.info(
                "Qwen3.5 FP8 overlap all-gather is on for token buckets of at "
                "least %d MiB per TP rank (%d tokens at %s, TP%d).",
                _MIN_PER_CHIP_SIZE_MB,
                min_tokens,
                str(model_dtype).removeprefix("torch."),
                tp_size,
            )


def _overlap_forward(
    self: Qwen3_5DecoderLayer,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    positions: torch.Tensor,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    num_tokens = positions.shape[-1]
    mlp: Any = self.mlp
    tp_size: int = mlp.tp_size
    layer_any: Any = self
    fp8_overlap = _is_sharded_residual_active(self, num_tokens)
    sharded_input = fp8_overlap and bool(kwargs.get("_tpu_sharded_input", False))
    is_first_layer = residual is None and not sharded_input

    x_q: torch.Tensor | None = None
    x_scale: torch.Tensor | None = None
    attn_fp8_mode: str | None = getattr(layer_any, "_tpu_overlap_attn_fp8_mode", None)
    if is_first_layer:
        if layer_any.uses_sharded_residual:
            # Unify input_ids.shape[0] and positions.shape[-1] in ShapeEnv so
            # layer 0's reduce-scatter matches subsequent narrows to num_tokens.
            # Done in every backbone trace, not only the FP8 one: the check
            # changes the backbone subgraph's inputs, and the warmup can only
            # hand a bucket between traces whose inputs match.
            # TODO(#4420): once the hand-over ignores SymInt order,
            # this no longer has to run in every trace.
            torch_check(
                hidden_states.shape[0] == num_tokens,
                lambda: "hidden_states and positions token counts must match",
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    elif sharded_input:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        x_q, x_scale = quantized_all_gather_fp8(hidden_states, get_tp_group())
        x_q = x_q.narrow(0, 0, num_tokens)
        x_scale = x_scale.narrow(0, 0, num_tokens)
        if attn_fp8_mode != "fp8_only":
            hidden_states = _dequant_fp8_rows(x_q, x_scale, hidden_states.dtype)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if fp8_overlap:
            x_q, x_scale = quantized_all_gather_fp8(hidden_states, get_tp_group())
            x_q = x_q.narrow(0, 0, num_tokens)
            x_scale = x_scale.narrow(0, 0, num_tokens)
            if attn_fp8_mode != "fp8_only":
                hidden_states = _dequant_fp8_rows(x_q, x_scale, hidden_states.dtype)

    if (
        envs.TPU_L0_GDN_PREQUANT_FP8
        and is_first_layer
        and fp8_overlap
        and x_q is None
        and attn_fp8_mode is not None
        and self.layer_type == "linear_attention"
        and hidden_states.ndim == 2
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.device.type != "cpu"
        and fp8_linear_op._ops
    ):
        x_q, x_scale = fp8_linear_op.quantize_fp8_activations(hidden_states)

    if (
        fp8_overlap
        and x_q is not None
        and x_scale is not None
        and attn_fp8_mode is not None
    ):
        if self.layer_type == "linear_attention":
            x_norm_bf16 = hidden_states if attn_fp8_mode == "fp8_and_bf16" else None
            attn = _forward_linear_attn_prequantized(
                self.linear_attn, x_q, x_scale, x_norm_bf16
            )
        else:
            attn = _forward_full_attn_prequantized(
                self.self_attn,
                x_q,
                x_scale,
                positions,
                fuse_attn_gate_fp8=getattr(layer_any, "_tpu_attn_gate_fp8", False),
            )
    elif self.layer_type == "linear_attention":
        attn = self.linear_attn(hidden_states=hidden_states)
    elif getattr(layer_any, "_tpu_attn_gate_fp8", False):
        qkv, _ = self.self_attn.qkv_proj(hidden_states)
        attn = _forward_full_attn_output(
            self.self_attn, qkv, positions, fuse_attn_gate_fp8=True
        )
    else:
        attn = self.self_attn(hidden_states=hidden_states, positions=positions)
    # out_proj / o_proj run with reduce_results=False: per-rank partial sum.
    if self.layer_scale:
        attn = attn * (self.attn_layer_scale.to(attn.dtype)[0] + 1)

    if layer_any.uses_sharded_residual:
        overlap = fp8_overlap
    else:
        min_tokens = _overlap_min_tokens(attn.shape[-1], tp_size, attn.element_size())
        overlap = (
            shape_variants.can_branch_on_token_count() and num_tokens >= min_tokens
        )
    h_q_tok: torch.Tensor | None = None
    h_scale_tok: torch.Tensor | None = None
    h_packed_tok: torch.Tensor | None = None
    sg_tok: torch.Tensor | None = None
    shared_obj = getattr(mlp.experts, "shared_experts", None)
    shared_layer = (
        None if shared_obj is None else getattr(shared_obj, "_layer", shared_obj)
    )
    routed = getattr(mlp.experts, "routed_experts", mlp.experts)
    routed_qm = getattr(routed, "quant_method", None)
    expert_gate = (
        None if shared_layer is None else getattr(shared_layer, "expert_gate", None)
    )
    dq_available = (
        getattr(envs, "TPU_MOE_DEQUANT_TO_COMPACT", False)
        and envs.TPU_SHARED_EXPERT_PREQUANT_FP8
        and getattr(self, "_tpu_shared_expert_prequant_fp8", False)
        and getattr(routed_qm, "_routing_moe_dq_op", None) is not None
    )
    shdn_available = (
        envs.TPU_RS3D_FUSE_SHARED_DOWN and fp8_overlap and not self.layer_scale
    )
    can_bypass_moe_runner = (
        (dq_available or shdn_available)
        and envs.TPU_USE_ROUTING_MOE
        and envs.TPU_ROUTING_MOE_UNREDUCED
        and shared_layer is not None
        and getattr(shared_layer, "gate_up_proj", None) is not None
        and getattr(shared_layer, "down_proj", None) is not None
        and getattr(shared_layer, "act_fn", None) is not None
        and getattr(mlp.experts, "gate", None) is None
        and getattr(mlp.experts, "routed_scaling_factor", 1.0) == 1.0
        and getattr(mlp.experts, "routed_input_transform", None) is None
        and getattr(mlp.experts, "routed_output_transform", None) is None
        and getattr(mlp.experts, "zero_expert_type", None) is None
        and not getattr(mlp.experts, "_fused_moe_decode_armed", False)
        and getattr(routed_qm, "_routing_moe_op", None) is not None
        and getattr(routed_qm, "_routing_moe_shared_rs_op", None) is None
    )
    if overlap:
        if fp8_overlap and not is_first_layer:
            attn_loc = _tp_reduce_scatter_dim0(attn, callsite="attn")
            h_loc, residual = self.post_attention_layernorm(attn_loc, residual)
        else:
            x_loc = _tp_reduce_scatter_dim0(attn + residual / tp_size, callsite="attn")
            h_loc = self.post_attention_layernorm(x_loc)
            if fp8_overlap:
                residual = x_loc
        logits_loc, _ = mlp.gate(h_loc)
        use_fp8_ag = fp8_overlap or (
            envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER
            and not envs.TPU_ATTN_MOE_OVERLAP_SHARDED_RESIDUAL
        )
        use_moe_dq = (
            can_bypass_moe_runner
            and dq_available
            and use_fp8_ag
            and h_loc.dtype == torch.bfloat16
        )
        sg_loc: torch.Tensor | None = None
        if use_moe_dq and expert_gate is not None:
            # Compute shared_expert_gate on local bf16 h_loc before AG to avoid
            # passing uint8 h_q_tok into MoERunner and reading full [M, H].
            sg_loc, _ = expert_gate(h_loc)
        can_pack_logits = (
            use_fp8_ag
            and envs.TPU_MOE_PACK_ROUTER_LOGITS
            and logits_loc.ndim == 2
            and logits_loc.shape[0] == h_loc.shape[0]
            and logits_loc.dtype in (torch.bfloat16, torch.float32)
        )
        if can_pack_logits:
            sg_loc_2d = (
                sg_loc
                if (
                    sg_loc is not None
                    and sg_loc.ndim == 2
                    and sg_loc.shape[0] == h_loc.shape[0]
                    and sg_loc.dtype == logits_loc.dtype
                )
                else None
            )
            extra_in = (
                torch.cat([logits_loc, sg_loc_2d], dim=-1)
                if sg_loc_2d is not None
                else logits_loc
            )
            if use_moe_dq:
                h_q, h_scale, extra_all, h_packed = quantized_all_gather_fp8(
                    h_loc,
                    get_tp_group(),
                    extra_payload=extra_in,
                    return_packed=True,
                )
                h_packed_tok = h_packed.narrow(0, 0, num_tokens)
            else:
                h_q, h_scale, extra_all = quantized_all_gather_fp8(
                    h_loc, get_tp_group(), extra_payload=extra_in
                )
            h_q_tok = h_q.narrow(0, 0, num_tokens)
            h_scale_tok = h_scale.narrow(0, 0, num_tokens)
            extra_tok = extra_all.narrow(0, 0, num_tokens)
            if sg_loc_2d is not None:
                n_logits = logits_loc.shape[-1]
                logits = extra_tok.narrow(-1, 0, n_logits)
                sg_tok = extra_tok.narrow(-1, n_logits, sg_loc_2d.shape[-1])
            else:
                logits = extra_tok
                if sg_loc is not None:
                    sg_tok = dense_sequence_parallel.all_gather_tokens(
                        sg_loc, num_tokens
                    )
            h = (
                h_q_tok
                if use_moe_dq
                else _dequant_fp8_rows(h_q_tok, h_scale_tok, h_loc.dtype)
            )
        elif use_fp8_ag:
            logits = dense_sequence_parallel.all_gather_tokens(logits_loc, num_tokens)
            if sg_loc is not None:
                sg_tok = dense_sequence_parallel.all_gather_tokens(sg_loc, num_tokens)
            if use_moe_dq:
                h_q, h_scale, h_packed = quantized_all_gather_fp8(
                    h_loc, get_tp_group(), return_packed=True
                )
                h_packed_tok = h_packed.narrow(0, 0, num_tokens)
            else:
                h_q, h_scale = quantized_all_gather_fp8(h_loc, get_tp_group())
            h_q_tok = h_q.narrow(0, 0, num_tokens)
            h_scale_tok = h_scale.narrow(0, 0, num_tokens)
            h = (
                h_q_tok
                if use_moe_dq
                else _dequant_fp8_rows(h_q_tok, h_scale_tok, h_loc.dtype)
            )
        else:
            logits = dense_sequence_parallel.all_gather_tokens(logits_loc, num_tokens)
            h = dense_sequence_parallel.all_gather_tokens(h_loc, num_tokens)
            use_moe_dq = False
    else:
        use_moe_dq = False
        h, residual = self.post_attention_layernorm(
            tensor_model_parallel_all_reduce(attn), residual
        )
        logits, _ = mlp.gate(h)
    if (
        can_bypass_moe_runner
        and shared_layer is not None
        and routed is not None
        and routed_qm is not None
        and (
            (use_moe_dq and h_q_tok is not None and h_scale_tok is not None)
            or (not use_moe_dq and h.dtype == torch.bfloat16)
        )
    ):
        from vllm_torchtpu.layers.adapter import moe_routing
        from vllm_torchtpu.layers.adapter import routing_moe as routing_moe_mod

        routing_moe = routing_moe_mod.routing_moe
        routing_moe_dequant = getattr(routing_moe_mod, "routing_moe_dequant", None)

        if (
            use_moe_dq
            and routing_moe_dequant is not None
            and h_q_tok is not None
            and h_scale_tok is not None
        ):
            _ACTIVE_SHARED_PREQUANT.append((h_q_tok, h_scale_tok))
            try:
                shared_gu, _ = shared_layer.gate_up_proj(h_q_tok)
            finally:
                _ACTIVE_SHARED_PREQUANT.pop()
            shared_act = shared_layer.act_fn(shared_gu)
            down_proj = shared_layer.down_proj
            w_down_raw = getattr(down_proj, "weight", None)
            w_down_scale = getattr(down_proj, "weight_scale", None)
            shdn_op = (
                _subgroup_rs_shdn_sg1_op
                if sg_tok is not None
                else _subgroup_rs_shdn_sg0_op
            )
            use_rs3d_shdn = (
                envs.TPU_RS3D_FUSE_SHARED_DOWN
                and fp8_overlap
                and not self.layer_scale
                and shdn_op is not None
                and (
                    not torch.compiler.is_compiling()
                    or shape_variants.can_branch_on_token_count()
                )
                and h_q_tok.shape[0]
                >= max(_subgroup_rs_divisor, _subgroup_rs_min_tokens)
                and h_q_tok.shape[0] % _subgroup_rs_divisor == 0
                and h_q_tok.shape[0] % (128 * _subgroup_rs_divisor) == 0
                and getattr(down_proj, "bias", None) is None
                and w_down_raw is not None
                and w_down_scale is not None
                and w_down_raw.dtype == torch.float8_e4m3fn
                and w_down_scale.shape == (h_q_tok.shape[1],)
                and shared_act.ndim == 2
                and (sg_tok is None or (sg_tok.ndim == 2 and sg_tok.shape[1] == 1))
            )
            if use_rs3d_shdn:
                assert w_down_raw is not None and w_down_scale is not None
                topk_weights, topk_ids = cast(Any, moe_routing).route(
                    routed,
                    h_q_tok,
                    logits,
                    topk_weights_float32=getattr(
                        routed_qm, "_tpu_topk_weights_float32", False
                    ),
                    weights_dtype=torch.bfloat16,
                )
                routed_out = routing_moe_dequant(
                    routed_qm,
                    routed,
                    h_packed_tok if h_packed_tok is not None else h_q_tok,
                    h_scale_tok,
                    topk_weights,
                    topk_ids,
                )
                w_down = (
                    w_down_raw.transpose(0, 1).contiguous()
                    if getattr(down_proj, "_tpu_keep_vllm_weight_layout", False)
                    else w_down_raw
                )
                return (
                    _tp_reduce_scatter_shared_down(
                        routed_out,
                        shared_act,
                        w_down,
                        w_down_scale,
                        sg_tok,
                    ),
                    residual,
                )
            if envs.TPU_RS3D_FUSE_SHARED_DOWN:
                topk_weights, topk_ids = cast(Any, moe_routing).route(
                    routed,
                    h_q_tok,
                    logits,
                    topk_weights_float32=getattr(
                        routed_qm, "_tpu_topk_weights_float32", False
                    ),
                    weights_dtype=torch.bfloat16,
                )
                routed_out = routing_moe_dequant(
                    routed_qm,
                    routed,
                    h_packed_tok if h_packed_tok is not None else h_q_tok,
                    h_scale_tok,
                    topk_weights,
                    topk_ids,
                )
                shared_out, _ = down_proj(shared_act)
                if sg_tok is not None:
                    shared_out = torch.sigmoid(sg_tok).to(shared_out.dtype) * shared_out
            else:
                shared_out, _ = down_proj(shared_act)
                if sg_tok is not None:
                    shared_out = torch.sigmoid(sg_tok).to(shared_out.dtype) * shared_out
                topk_weights, topk_ids = cast(Any, moe_routing).route(
                    routed,
                    h_q_tok,
                    logits,
                    topk_weights_float32=getattr(
                        routed_qm, "_tpu_topk_weights_float32", False
                    ),
                    weights_dtype=torch.bfloat16,
                )
                routed_out = routing_moe_dequant(
                    routed_qm,
                    routed,
                    h_packed_tok if h_packed_tok is not None else h_q_tok,
                    h_scale_tok,
                    topk_weights,
                    topk_ids,
                )
            out = shared_out + routed_out
        else:
            if expert_gate is not None:
                sg_tok, _ = expert_gate(h)
            if (
                envs.TPU_SHARED_EXPERT_PREQUANT_FP8
                and h_q_tok is not None
                and h_scale_tok is not None
                and getattr(self, "_tpu_shared_expert_prequant_fp8", False)
            ):
                _ACTIVE_SHARED_PREQUANT.append((h_q_tok, h_scale_tok))
                try:
                    shared_gu, _ = shared_layer.gate_up_proj(h)
                finally:
                    _ACTIVE_SHARED_PREQUANT.pop()
            else:
                shared_gu, _ = shared_layer.gate_up_proj(h)
            shared_act = shared_layer.act_fn(shared_gu)
            down_proj = shared_layer.down_proj
            w_down_raw = getattr(down_proj, "weight", None)
            w_down_scale = getattr(down_proj, "weight_scale", None)
            shdn_op = (
                _subgroup_rs_shdn_sg1_op
                if sg_tok is not None
                else _subgroup_rs_shdn_sg0_op
            )
            use_rs3d_shdn = (
                envs.TPU_RS3D_FUSE_SHARED_DOWN
                and fp8_overlap
                and not self.layer_scale
                and shdn_op is not None
                and (
                    not torch.compiler.is_compiling()
                    or shape_variants.can_branch_on_token_count()
                )
                and h.shape[0] >= max(_subgroup_rs_divisor, _subgroup_rs_min_tokens)
                and h.shape[0] % _subgroup_rs_divisor == 0
                and h.shape[0] % (128 * _subgroup_rs_divisor) == 0
                and getattr(down_proj, "bias", None) is None
                and w_down_raw is not None
                and w_down_scale is not None
                and w_down_raw.dtype == torch.float8_e4m3fn
                and w_down_scale.shape == (h.shape[1],)
                and shared_act.ndim == 2
                and (sg_tok is None or (sg_tok.ndim == 2 and sg_tok.shape[1] == 1))
            )
            topk_weights, topk_ids = moe_routing.route(
                routed,
                h,
                logits,
                topk_weights_float32=getattr(
                    routed_qm, "_tpu_topk_weights_float32", False
                ),
            )
            routed_out = routing_moe(routed_qm, routed, h, topk_weights, topk_ids)
            if use_rs3d_shdn:
                assert w_down_raw is not None and w_down_scale is not None
                w_down = (
                    w_down_raw.transpose(0, 1).contiguous()
                    if getattr(down_proj, "_tpu_keep_vllm_weight_layout", False)
                    else w_down_raw
                )
                return (
                    _tp_reduce_scatter_shared_down(
                        routed_out,
                        shared_act,
                        w_down,
                        w_down_scale,
                        sg_tok,
                    ),
                    residual,
                )
            shared_out, _ = down_proj(shared_act)
            if sg_tok is not None:
                shared_out = torch.sigmoid(sg_tok).to(shared_out.dtype) * shared_out
            out = shared_out + routed_out
    elif (
        envs.TPU_SHARED_EXPERT_PREQUANT_FP8
        and h_q_tok is not None
        and h_scale_tok is not None
        and getattr(self, "_tpu_shared_expert_prequant_fp8", False)
    ):
        _ACTIVE_SHARED_PREQUANT.append((h_q_tok, h_scale_tok))
        try:
            out = mlp.experts(hidden_states=h, router_logits=logits)
        finally:
            _ACTIVE_SHARED_PREQUANT.pop()
    else:
        out = mlp.experts(hidden_states=h, router_logits=logits)
    if self.layer_scale:
        out = out * (self.ffn_layer_scale.to(out.dtype)[0] + 1)
    if fp8_overlap:
        return _tp_reduce_scatter_dim0(out, callsite="moe"), residual
    if overlap:
        out = out + attn
    return tensor_model_parallel_all_reduce(out), residual


def _overlap_model_forward(
    self: Qwen3_5Model,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
    """Run Qwen3.5 model forward and all-gather sharded FP8 overlap outputs at exit."""
    out: Any = _orig_model_forward(
        self,
        input_ids=input_ids,
        positions=positions,
        intermediate_tensors=intermediate_tensors,
        inputs_embeds=inputs_embeds,
    )
    num_tokens = positions.shape[-1]
    first_layer: Any = self.layers[self.start_layer]
    is_tuple = isinstance(out, tuple)
    hidden_states: torch.Tensor = out[0] if is_tuple else out
    if not _is_sharded_residual_active(first_layer, num_tokens):
        return out
    if not is_tuple:
        return all_gather_sharded_stream(hidden_states, [], num_tokens)[0]
    aux = list(out[1])
    # Layer id 0 is captured before layer 0 runs, so it still holds every row.
    full_rows = aux[:1] if 0 in self.aux_hidden_state_layers else []
    hidden_states, sharded = all_gather_sharded_stream(
        hidden_states, aux[len(full_rows) :], num_tokens
    )
    return hidden_states, [*full_rows, *sharded]


def maybe_patch_qwen3_5_attn_moe_overlap(
    model_config: ModelConfig | None,
) -> bool | None:
    """Returns False until a Qwen3.5 MoE model config is available."""
    if not envs.TPU_ATTN_MOE_OVERLAP:
        if envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER:
            msg = (
                "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER requires TPU_ATTN_MOE_OVERLAP=True"
            )
            raise ValueError(msg)
        if envs.TPU_ROUTING_MOE_UNREDUCED:
            raise ValueError(
                "TPU_ROUTING_MOE_UNREDUCED requires TPU_ATTN_MOE_OVERLAP=True"
            )
        return None
    if (
        model_config is None
        or model_config.hf_text_config.model_type != "qwen3_5_moe_text"
    ):
        return False
    if envs.USE_MOE_FUSED_EP_KERNEL:
        raise ValueError("TPU_ATTN_MOE_OVERLAP requires USE_MOE_FUSED_EP_KERNEL=False")
    if envs.TPU_USE_ROUTING_MOE and not envs.TPU_ROUTING_MOE_UNREDUCED:
        raise ValueError("TPU_ATTN_MOE_OVERLAP requires TPU_USE_ROUTING_MOE=False")
    if envs.TPU_ROUTING_MOE_UNREDUCED:
        if not envs.TPU_USE_ROUTING_MOE:
            raise ValueError(
                "TPU_ROUTING_MOE_UNREDUCED requires TPU_USE_ROUTING_MOE=True"
            )
        if getattr(envs, "TPU_MOE_ALLOW_REPLICATED_REMOTE_SCATTER", False) or getattr(
            envs, "TPU_MOE_REMOTE_SCATTER_FP8", False
        ):
            raise ValueError(
                "TPU_ROUTING_MOE_UNREDUCED is mutually exclusive with "
                "replicated remote scatter"
            )
    if envs.TPU_MOE_SEQUENCE_PARALLEL:
        raise ValueError(
            "TPU_ATTN_MOE_OVERLAP requires TPU_MOE_SEQUENCE_PARALLEL=False"
        )
    global _subgroup_rs_op, _subgroup_rs_attn_op, _subgroup_rs_moe_op
    global _subgroup_rs_prequant_op, _subgroup_rs_prefill_cond_op
    global _subgroup_rs_shdn_sg1_op, _subgroup_rs_shdn_sg0_op
    _subgroup_rs_op = None
    _subgroup_rs_attn_op = None
    _subgroup_rs_moe_op = None
    _subgroup_rs_prequant_op = None
    _subgroup_rs_prefill_cond_op = None
    _subgroup_rs_shdn_sg1_op = None
    _subgroup_rs_shdn_sg0_op = None
    if envs.TPU_SUBGROUP_REDUCE_SCATTER and not envs.TPU_ROUTING_MOE_UNREDUCED:
        raise ValueError(
            "TPU_SUBGROUP_REDUCE_SCATTER requires TPU_ROUTING_MOE_UNREDUCED=True"
        )
    Qwen3_5DecoderLayer.__init__ = _patched_init
    Qwen3_5DecoderLayer.forward = _overlap_forward
    if (
        envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER
        and envs.TPU_ATTN_MOE_OVERLAP_SHARDED_RESIDUAL
    ):
        Qwen3_5Model.__init__ = _patched_model_init
        Qwen3_5Model.forward = _overlap_model_forward
    logger.info("Applied TPU patch: Qwen3.5 MoE attention-to-MoE collective overlap.")
    return None
