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
from typing import TYPE_CHECKING, Any

import torch
from torch import _check as torch_check
from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5Model

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.collectives import quantized_all_gather
from vllm_torchtpu.layers.adapter import dense_sequence_parallel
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
_A2A_OVERLAP_MIN_TOKENS = 2048


def _overlap_min_tokens(hidden_size: int, tp_size: int, element_size: int) -> int:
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


def _patched_init(
    self: Qwen3_5DecoderLayer,
    vllm_config: Any,
    layer_type: str,
    prefix: str = "",
) -> None:
    _orig_init(self, vllm_config, layer_type, prefix=prefix)
    _configure_layer(self)
    # _patched_model_init enables this on backbone layers, whose
    # Qwen3_5Model.forward all-gathers the sharded output; MTP layers keep False.
    layer_any: Any = self
    layer_any.uses_sharded_residual = False
    layer_any.fp8_overlap_min_tokens = None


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
        if not isinstance(model_dtype, torch.dtype):
            msg = (
                "TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER expects resolved torch.dtype "
                f"in vllm_config.model_config.dtype, got {model_dtype!r}"
            )
            raise TypeError(msg)
        tp_size: int = layers[0].mlp.tp_size
        hidden_size: int = self.config.hidden_size
        min_tokens = _overlap_min_tokens(hidden_size, tp_size, model_dtype.itemsize)
        for layer in layers:
            layer.uses_sharded_residual = True
            layer.fp8_overlap_min_tokens = min_tokens
        logger.info(
            "Qwen3.5 FP8 overlap all-gather is on for token buckets of at least "
            "%d MiB per TP rank (%d tokens at %s, TP%d).",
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
    is_first_layer = residual is None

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
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if fp8_overlap:
            hidden_states = quantized_all_gather(hidden_states, get_tp_group()).narrow(
                0, 0, num_tokens
            )

    if self.layer_type == "linear_attention":
        attn = self.linear_attn(hidden_states=hidden_states)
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
        logits = dense_sequence_parallel.all_gather_tokens(logits_loc, num_tokens)
        if fp8_overlap:
            h = quantized_all_gather(h_loc, get_tp_group()).narrow(0, 0, num_tokens)
        else:
            h = dense_sequence_parallel.all_gather_tokens(h_loc, num_tokens)
    else:
        h, residual = self.post_attention_layernorm(
            tensor_model_parallel_all_reduce(attn), residual
        )
        logits, _ = mlp.gate(h)
    shared_obj = getattr(mlp.experts, "shared_experts", None)
    shared_layer = (
        None if shared_obj is None else getattr(shared_obj, "_layer", shared_obj)
    )
    routed = getattr(mlp.experts, "routed_experts", mlp.experts)
    routed_qm = getattr(routed, "quant_method", None)
    expert_gate = (
        None if shared_layer is None else getattr(shared_layer, "expert_gate", None)
    )
    can_decompose_shared_down = (
        envs.TPU_RS3D_FUSE_SHARED_DOWN
        and envs.TPU_USE_ROUTING_MOE
        and envs.TPU_ROUTING_MOE_UNREDUCED
        and fp8_overlap
        and not self.layer_scale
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
        and h.dtype == torch.bfloat16
    )
    if can_decompose_shared_down and shared_layer is not None and routed_qm is not None:
        from vllm_torchtpu.layers.adapter import moe_routing
        from vllm_torchtpu.layers.adapter.routing_moe import routing_moe

        sg_tok: torch.Tensor | None = None
        if expert_gate is not None:
            sg_tok, _ = expert_gate(h)
        shared_gu, _ = shared_layer.gate_up_proj(h)
        shared_act = shared_layer.act_fn(shared_gu)
        down_proj = shared_layer.down_proj
        w_down_raw = getattr(down_proj, "weight", None)
        w_down_scale = getattr(down_proj, "weight_scale", None)
        shdn_op = (
            _subgroup_rs_shdn_sg1_op if sg_tok is not None else _subgroup_rs_shdn_sg0_op
        )
        use_rs3d_shdn = (
            shdn_op is not None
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
            topk_weights_float32=getattr(routed_qm, "_tpu_topk_weights_float32", False),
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
    if envs.TPU_ROUTING_MOE_UNREDUCED and not envs.TPU_USE_ROUTING_MOE:
        raise ValueError("TPU_ROUTING_MOE_UNREDUCED requires TPU_USE_ROUTING_MOE=True")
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
    if envs.TPU_ATTN_MOE_OVERLAP_FP8_ALL_GATHER:
        Qwen3_5Model.__init__ = _patched_model_init
        Qwen3_5Model.forward = _overlap_model_forward
    logger.info("Applied TPU patch: Qwen3.5 MoE attention-to-MoE collective overlap.")
    return None
