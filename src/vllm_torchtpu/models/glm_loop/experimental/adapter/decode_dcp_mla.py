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
"""Dedicated Decode Standard (Prelude/Coda), Cycle-0 & Cycle-1 MLA adapters.

Provenance: model-owned specializations extracted at commit ``98c1cb1732`` from
``src/vllm_torchtpu/layers/adapter/attention.py`` and
``src/vllm_torchtpu/layers/adapter/custom_ops/mla_attention_op.py``.
Changes from source:
* Zero ``layer.__dict__`` side-channel mutations: Cycle 0 returns an explicit
  SSA ``EphemeralGkv`` passed directly into Cycle 1's ``forward()``.
* All custom ops namespaced under ``pallas::glm_loop_decode_*``.
* Drops unused ``local_head_swa`` and PP4 slot-GKV branches.
* Adds ``DecodeDCPStandardMLAAttention`` for Prelude/Coda Decode slots with
  ``T in {32, 48}`` DCP=2 live-row tuning and pre-split FP8 ``qkv_a_proj``
  plus shared single-RoPE KV hoisting on Shared-Indexer Decode layers.
* Kept without ``from __future__ import annotations`` so ``torch_tpu``'s
  ``jax_op`` signature verifier sees real ``jax.Array`` annotations.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

import jax
import torch
import torch.nn as nn
from jax.sharding import PartitionSpec as P
from torch.tpu import pallas
from vllm.compilation import backends as vllm_compilation_backends
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.linear import DCPGroupColumnParallelLinear
from vllm.model_executor.layers.rotary_embedding.common import (
    rotate_gptj,
    rotate_neox,
)
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
)

import vllm_torchtpu.envs as envs  # experimental-env-read: decode op toggles
from vllm_torchtpu import rope_in_graph
from vllm_torchtpu.distributed.dcp import DCP_AXIS_NAME
from vllm_torchtpu.kernels.experimental.pcp_streaming_rpa.vllm_adapter import (
    pcp_streaming_jax_op,
)
from vllm_torchtpu.layers.adapter.attention import (
    PallasMLAttentionBackendImpl,
    _use_glm52_sparse_mla,
    sparse_mla_sc_gather_ring,
)
from vllm_torchtpu.layers.adapter.cp_mla_attention import (
    merge_attn_lse_pair,
    merge_rank0_window_lse,
)
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUMLAAttention,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU
from vllm_torchtpu.layers.adapter.rotary_embedding import (
    TPU_ROPE_CLASSES,
    _apply_compact_neox_rope_fp32,
)
from vllm_torchtpu.layers.core.attention_interface import (
    sparse_mla_attention_dcp_unified,
    sparse_mla_attention_unified,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.glm_loop.experimental.adapter.mla_common import (
    EphemeralGkv,
    empty_cache_probe_output,
    project_out,
    project_q_nope,
)
from vllm_torchtpu.models.glm_loop.experimental.ops.dual_bank_decode import (
    prequantized_fp8_matmul_hbm,
    sparse_mla_dcp_export_gathered_unified,
    sparse_mla_dcp_from_gathered_kv,
    sparse_mla_dcp_standard_unified,
    sparse_mla_dual_bank_decode_from_gathered_kv,
    sparse_mla_export_gathered_unified,
    sparse_mla_from_gathered_kv,
)
from vllm_torchtpu.models.glm_loop.experimental.ops.swa_compact import (
    dual_bank_window_compact_unified,
)
from vllm_torchtpu.models.glm_loop.experimental.parallel.dcp_decode import (
    gather_dcp_queries,
    make_dcp_is_rank0_buffer,
    merge_dcp_decode_outputs,
)
from vllm_torchtpu.models.glm_loop.ops.dual_bank_mla import (
    dual_bank_prefix_read_lse,
    dual_bank_window_lse,
)
from vllm_torchtpu.models.vllm.vllm_model_wrapper_context import (
    get_vllm_model_wrapper_context,
)
from vllm_torchtpu.pcp_sharding_plan import PcpShardingPlanName
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_torchtpu.kernels.mla.kv_cache_utils import SparseMLAKVCacheSpec

logger = init_logger(__name__)

_DCP_EXPORT_INPUT_SPECS = (
    P(DCP_AXIS_NAME),
    P(),
    P(),
    P(),
    P(),
    P(DCP_AXIS_NAME),
    P(),
    P(),
    P(),
    P(),
)
_DCP_ATTN_OUTPUT_SPECS = (
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
)
_DCP_EXPORT_OUTPUT_SPECS = (
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
)
_DCP_GATHERED_INPUT_SPECS = (
    P(),
    P(),
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(),
    P(),
)
_DCP_GATHERED_OUTPUT_SPECS = (
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
)
_DCP_PREFIX_READ_U_INPUT_SPECS = (
    P(DCP_AXIS_NAME),
    P(),
    P(),
    P(DCP_AXIS_NAME),
    P(),
    P(),
    P(),
)
_DCP_PREFIX_READ_SPLIT_INPUT_SPECS = (
    P(DCP_AXIS_NAME),
    P(DCP_AXIS_NAME),
    P(),
    P(),
    P(DCP_AXIS_NAME),
    P(),
    P(),
    P(),
)


@dataclass(frozen=True)
class _SourceMlaRef:
    """Non-``nn.Module`` holder for Cycle 0's attention core."""

    mla: VllmTPUMLAAttention


@dataclass(frozen=True)
class _FusedQkvARef:
    """Non-``nn.Module`` holder for a layer's ``fused_qkv_a_proj`` linear."""

    linear: Any
    q_lora_rank: int


_decode_fp8_hbm_op: Any = None


def _get_decode_fp8_hbm_op() -> Any:
    """Return cached ``pallas::glm_loop_decode_fp8_hbm_matmul`` custom op."""
    global _decode_fp8_hbm_op
    if _decode_fp8_hbm_op is not None:
        return _decode_fp8_hbm_op
    op = pallas.jax_op(
        "pallas::glm_loop_decode_fp8_hbm_matmul", prequantized_fp8_matmul_hbm
    )

    def _fake(
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        w_q: torch.Tensor,
        w_scale: torch.Tensor,
    ) -> torch.Tensor:
        del x_scale, w_scale
        return x_q.new_empty((x_q.shape[0], w_q.shape[-1]), dtype=torch.bfloat16)

    op.register_fake(_fake)
    _decode_fp8_hbm_op = op
    return op


def _project_q_b_hbm_or_default(q_b_proj: Any, q_c: torch.Tensor) -> torch.Tensor:
    """Run hoisted Decode ``q_b_proj`` through the HBM DMA ring when eligible.

    Only invoked on Shared-Indexer layers with pre-split ``fused_qkv_a_proj``,
    where XLA MSA prefetches ``w_q_a`` into VMEM right before ``q_b_proj`` and
    leaves ``q_b_proj`` in HBM. Falls back to ``q_b_proj(q_c)[0]`` for non-TPU,
    non-FP8, online-FP8, biased, or gathered projections.
    """
    quant_method = getattr(q_b_proj, "quant_method", None)
    raw_weight: Any = getattr(q_b_proj, "weight", None)
    raw_scale: Any = getattr(q_b_proj, "weight_scale", None)
    if (
        q_c.device.type == "tpu"
        and isinstance(quant_method, VllmFp8LinearMethodTPU)
        and not getattr(quant_method, "online_fp8", False)
        and not getattr(q_b_proj, "gather_output", False)
        and getattr(q_b_proj, "bias", None) is None
        and getattr(q_b_proj, WEIGHT_FLIPPED_ATTR, False)
        and isinstance(raw_weight, torch.Tensor)
        and isinstance(raw_scale, torch.Tensor)
        and raw_weight.device.type == "tpu"
        and raw_weight.dtype == torch.float8_e4m3fn
        and raw_scale.dtype == torch.float32
        and raw_weight.ndim == 2
        and raw_scale.ndim == 1
        and raw_weight.shape[1] == raw_scale.shape[0]
    ):
        try:
            quant_method.validate_prequantized_config(q_b_proj)
        except NotImplementedError:
            return q_b_proj(q_c)[0]
        q_c_q, q_c_scale = fp8_linear_op.quantize_fp8_activations(q_c)
        return _get_decode_fp8_hbm_op()(q_c_q, q_c_scale, raw_weight, raw_scale)
    return q_b_proj(q_c)[0]


class _SplitFp8QkvAProj(nn.Module):
    """Pre-split canonical per-channel FP8 ``q_a_proj`` and ``kv_a_proj``.

    Splitting ``fused_qkv_a_proj`` ([K, q_lora + kv_dim]) once at weight load
    lets Shared-Indexer Decode layers compute the cheap ``kv_a_proj`` first so
    ``kv_cache_scatter`` and ``sc_native_sc_gather`` launch ahead of
    ``q_a_proj`` (while ``q_a_proj`` overlaps with SparseCore gather). Sharing
    one ``quantize_fp8_activations(hidden_states)`` call preserves bit-exact
    outputs, and freeing the fused buffers keeps HBM usage invariant.
    """

    def __init__(
        self,
        w_q_a: torch.Tensor,
        s_q_a: torch.Tensor,
        w_kv_a: torch.Tensor,
        s_kv_a: torch.Tensor,
    ) -> None:
        super().__init__()
        self.w_q_a = nn.Parameter(w_q_a, requires_grad=False)
        self.s_q_a = nn.Parameter(s_q_a, requires_grad=False)
        self.w_kv_a = nn.Parameter(w_kv_a, requires_grad=False)
        self.s_kv_a = nn.Parameter(s_kv_a, requires_grad=False)

    @classmethod
    def try_build_from_fused_with_reason(
        cls,
        fused_linear: Any,
        q_lora_rank: int,
        *,
        require_tpu: bool = True,
    ) -> tuple["_SplitFp8QkvAProj | None", str | None]:
        """Build from a canonical per-channel FP8 ``fused_qkv_a_proj``, else
        return ``(None, reason)`` so callers log why hoisting stayed off."""
        quant_method = getattr(fused_linear, "quant_method", None)
        if not isinstance(quant_method, VllmFp8LinearMethodTPU):
            return None, f"quant_method is {type(quant_method).__name__}"
        if getattr(quant_method, "online_fp8", False):
            return (
                None,
                "online_fp8 requires fused weight to stay intact for validation",
            )
        raw_weight: Any = getattr(fused_linear, "weight", None)
        if (
            raw_weight is None
            or not isinstance(raw_weight, torch.Tensor)
            or raw_weight.numel() == 0
        ):
            return None, "fused weight missing or empty"
        if require_tpu and raw_weight.device.type != "tpu":
            return None, f"fused weight is on {raw_weight.device.type}, expected tpu"
        if not getattr(fused_linear, WEIGHT_FLIPPED_ATTR, False):
            return None, f"fused weight not transposed ({WEIGHT_FLIPPED_ATTR}=False)"
        try:
            quant_method.validate_prequantized_config(fused_linear)
        except NotImplementedError as exc:
            return None, str(exc)
        raw_scale: Any = getattr(fused_linear, "weight_scale", None)
        if (
            raw_scale is None
            or not isinstance(raw_scale, torch.Tensor)
            or raw_weight.dtype != torch.float8_e4m3fn
            or raw_scale.dtype != torch.float32
            or raw_weight.ndim != 2
            or raw_scale.ndim != 1
            or raw_weight.shape[1] != raw_scale.shape[0]
            or raw_weight.shape[1] <= q_lora_rank
        ):
            return (
                None,
                "incompatible canonical FP8 weight/scale dtype or shape",
            )
        fp8_linear_op.register_fp8_linear_ops()
        _get_decode_fp8_hbm_op()
        w_q_a = fresh_buffer(raw_weight[:, :q_lora_rank])
        s_q_a = fresh_buffer(raw_scale[:q_lora_rank])
        w_kv_a = fresh_buffer(raw_weight[:, q_lora_rank:])
        s_kv_a = fresh_buffer(raw_scale[q_lora_rank:])
        if raw_weight.device.type == "tpu":
            synchronize_tensors([w_q_a, s_q_a, w_kv_a, s_kv_a])
        # Free the original fused buffers so total HBM stays identical.
        fused_linear.weight.data = torch.empty(
            0, dtype=raw_weight.dtype, device=raw_weight.device
        )
        fused_linear.weight_scale.data = torch.empty(
            0, dtype=raw_scale.dtype, device=raw_scale.device
        )
        return cls(w_q_a=w_q_a, s_q_a=s_q_a, w_kv_a=w_kv_a, s_kv_a=s_kv_a), None

    @classmethod
    def try_build_from_fused(
        cls,
        fused_linear: Any,
        q_lora_rank: int,
        *,
        require_tpu: bool = True,
    ) -> "_SplitFp8QkvAProj | None":
        """Build from a canonical per-channel FP8 ``fused_qkv_a_proj``, else None."""
        split_mod, _ = cls.try_build_from_fused_with_reason(
            fused_linear, q_lora_rank, require_tpu=require_tpu
        )
        return split_mod

    def project_kv(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        return fp8_linear_op.prequantized_fp8_matmul(
            x_q, x_scale, self.w_kv_a, self.s_kv_a
        )

    def project_q(self, x_q: torch.Tensor, x_scale: torch.Tensor) -> torch.Tensor:
        return fp8_linear_op.prequantized_fp8_matmul(
            x_q, x_scale, self.w_q_a, self.s_q_a
        )


@dataclass(frozen=True)
class _PreparedDecodeInputs:
    """QKV latents, RoPE, Top-K indices, and optional qrep views for one layer."""

    q_nope: torch.Tensor
    q_pe: torch.Tensor
    kv_c_normed: torch.Tensor
    k_pe: torch.Tensor
    topk_indices: torch.Tensor | None
    q_dcp_replicated: tuple[torch.Tensor, torch.Tensor] | None
    output_gate: torch.Tensor | None
    num_tokens: int


def _make_single_tensor_rotator(
    rotary_emb: Any,
    positions: torch.Tensor,
    ref_tensor: torch.Tensor,
):
    """Build a single-tensor RoPE callable sharing one ``(cos, sin)`` lookup.

    Computes ``cos``/``sin`` once for ``positions`` so Shared-Indexer Decode
    layers can rotate ``k_pe`` before ``q_a_proj`` and ``q_pe`` after
    ``q_b_proj`` without duplicating ``cos_sin_cache.index_select`` or launching
    extra ``pallas::rope_gptj_fp32_bitcast`` kernels. Returns ``None`` for
    unrecognized RoPE modules so callers fall back to ``rotary_emb`` cleanly.
    """
    if isinstance(rotary_emb, DeepseekScalingRotaryEmbedding):
        spec = getattr(rotary_emb, "_in_graph_spec", None)
        if spec is not None:
            cos_sin = rope_in_graph.eval_spec_cos_sin(
                spec, positions, rotary_emb.cos_sin_cache.dtype
            )
        else:
            cos_sin = rotary_emb.cos_sin_cache.index_select(0, positions)
        cos, sin = cos_sin.chunk(2, dim=-1)
        if rotary_emb.is_neox_style:
            cos = torch.cat((cos, cos), dim=-1).unsqueeze(-2)
            sin = torch.cat((sin, sin), dim=-1).unsqueeze(-2)
            rotate_fn = rotate_neox
        else:
            cos = cos.repeat_interleave(2, dim=-1).unsqueeze(-2)
            sin = sin.repeat_interleave(2, dim=-1).unsqueeze(-2)
            rotate_fn = rotate_gptj
        rotary_dim = rotary_emb.rotary_dim
        head_size = rotary_emb.head_size

        def _rotate_ds(x: torch.Tensor) -> torch.Tensor:
            x_rot = x[..., :rotary_dim]
            x_rot = x_rot * cos + rotate_fn(x_rot) * sin
            if rotary_dim < head_size:
                return torch.cat((x_rot, x[..., rotary_dim:]), dim=-1)
            return x_rot

        return _rotate_ds

    if isinstance(rotary_emb, tuple(TPU_ROPE_CLASSES.values())):
        spec = getattr(rotary_emb, "_in_graph_spec", None)
        if spec is not None:
            pos_for_freq, num_tokens = rope_in_graph._prepare_in_graph_positions(
                positions, spec.dim_modalities, is_mrope=spec.is_mrope
            )
            target_dtype = (
                ref_tensor.dtype if spec.match_query_dtype else spec.cache_dtype
            )
            cos_sin = rope_in_graph.eval_spec_cos_sin(spec, pos_for_freq, target_dtype)
            cos, sin = cos_sin.chunk(2, dim=-1)
            head_size = rotary_emb.head_size
            rotary_dim = spec.rotary_dim
            is_neox_style = spec.is_neox_style

            def _rotate_spec(x: torch.Tensor) -> torch.Tensor:
                return rope_in_graph.rotate_fp32(
                    x,
                    cos,
                    sin,
                    num_tokens=num_tokens,
                    head_size=head_size,
                    rotary_dim=rotary_dim,
                    is_neox_style=is_neox_style,
                )

            return _rotate_spec

        cos_sin_cache = rotary_emb._match_cos_sin_cache_dtype(ref_tensor)
        pos_flat = positions.flatten()
        num_tokens = pos_flat.shape[0]
        cos_sin = cos_sin_cache.index_select(0, pos_flat)
        cos, sin = cos_sin.chunk(2, dim=-1)
        head_size = rotary_emb.head_size
        rotary_dim = rotary_emb.rotary_dim
        is_neox_style = rotary_emb.is_neox_style
        if is_neox_style and cos.shape[-1] < rotary_dim // 2:
            cos_f32 = cos.unsqueeze(1).to(torch.float32)
            sin_f32 = sin.unsqueeze(1).to(torch.float32)

            def _rotate_compact(x: torch.Tensor) -> torch.Tensor:
                return _apply_compact_neox_rope_fp32(
                    x.view(num_tokens, -1, head_size),
                    rotary_dim,
                    cos_f32,
                    sin_f32,
                ).reshape(x.shape)

            return _rotate_compact

        def _rotate_fp32(x: torch.Tensor) -> torch.Tensor:
            return rope_in_graph.rotate_fp32(
                x,
                cos,
                sin,
                num_tokens=num_tokens,
                head_size=head_size,
                rotary_dim=rotary_dim,
                is_neox_style=is_neox_style,
            )

        return _rotate_fp32

    return None


def _prepare_decode_qkv_and_topk(
    wrapper: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    split_qkv_a: _SplitFp8QkvAProj | None = None,
    hoist_kv: bool = True,
) -> _PreparedDecodeInputs:
    """Compute Q/KV projections, RoPE, Top-K indices, and rank-invariant qrep views.

    When ``split_qkv_a`` is present and ``hoist_kv`` is True (Shared-Indexer
    Prelude, Cycle-0, and Coda Decode layers), ``kv_a_proj`` and ``k_pe`` RoPE
    are emitted before ``q_a_proj`` using a single shared ``(cos, sin)`` lookup
    so XLA schedules ``kv_cache_scatter`` and ``sc_native_sc_gather`` ahead of
    ``q_a_proj`` with zero extra RoPE gathers or bitcast kernels.
    """
    if split_qkv_a is not None:
        x_q, x_scale = fp8_linear_op.quantize_fp8_activations(hidden_states)
        kv_lora = split_qkv_a.project_kv(x_q, x_scale)
        kv_c_normed, k_pe = wrapper._split_kv_lora(kv_lora)
        k_pe = k_pe.unsqueeze(1)
        rotator = (
            _make_single_tensor_rotator(wrapper.rotary_emb, positions, k_pe)
            if hoist_kv and wrapper.rotary_emb is not None
            else None
        )
        if rotator is not None:
            k_pe_dtype = k_pe.dtype
            k_pe = rotator(k_pe).to(dtype=k_pe_dtype)

        q_c = split_qkv_a.project_q(x_q, x_scale)
        q_c = wrapper.q_a_layernorm(q_c)
        q = _project_q_b_hbm_or_default(wrapper.q_b_proj, q_c)
        output_gate = None

        q = q.view(-1, wrapper.num_heads * wrapper.dcp_group_size, wrapper.qk_head_dim)
        q_nope, q_pe = q.split(
            [wrapper.qk_nope_head_dim, wrapper.qk_rope_head_dim], dim=-1
        )
        if wrapper.rotary_emb is not None:
            if rotator is not None:
                q_pe_dtype = q_pe.dtype
                q_pe = rotator(q_pe).to(dtype=q_pe_dtype)
            else:
                q_pe_dtype = q_pe.dtype
                k_pe_dtype = k_pe.dtype
                q_pe, k_pe = wrapper.rotary_emb(positions, q_pe, k_pe)
                q_pe = q_pe.to(dtype=q_pe_dtype)
                k_pe = k_pe.to(dtype=k_pe_dtype)
    else:
        q_c, kv_lora, output_gate = wrapper._project_qkv_a(hidden_states)
        if q_c is not None:
            q_c = wrapper.q_a_layernorm(q_c)
            q = wrapper.q_b_proj(q_c)[0]
        else:
            q = wrapper.q_proj(hidden_states)[0]
        kv_c_normed, k_pe = wrapper._split_kv_lora(kv_lora)

        q = q.view(-1, wrapper.num_heads * wrapper.dcp_group_size, wrapper.qk_head_dim)
        q_nope, q_pe = q.split(
            [wrapper.qk_nope_head_dim, wrapper.qk_rope_head_dim], dim=-1
        )
        k_pe = k_pe.unsqueeze(1)

        if wrapper.rotary_emb is not None:
            q_pe_dtype = q_pe.dtype
            k_pe_dtype = k_pe.dtype
            q_pe, k_pe = wrapper.rotary_emb(positions, q_pe, k_pe)
            q_pe = q_pe.to(dtype=q_pe_dtype)
            k_pe = k_pe.to(dtype=k_pe_dtype)

    topk_indices = None
    if wrapper.is_sparse:
        if wrapper.indexer is not None and not wrapper.skip_topk:
            topk_index = wrapper.indexer(
                hidden_states, q_c, positions, wrapper.indexer_rope_emb
            )
        else:
            topk_index = wrapper.topk_indices_buffer
        assert topk_index is not None
        topk_indices = topk_index[: hidden_states.shape[0]]

    q_dcp_replicated = None
    if wrapper.dcp_q_replicate:
        if wrapper.is_sparse:
            q_dcp_replicated = (q_nope, q_pe)
        q_proj_layer = cast(DCPGroupColumnParallelLinear, wrapper._q_proj_layer())
        if q_dcp_replicated is not None and topk_indices is not None:
            # Rank-invariant slice keeps TP0/TP1 FX graphs identical for peer replay.
            n = q_nope.shape[-2] // q_proj_layer.group_size
            q_nope, q_pe = q_nope[..., :n, :], q_pe[..., :n, :]
        else:
            local_view = q_proj_layer._local_view
            q_nope, q_pe = local_view(q_nope), local_view(q_pe)

    return _PreparedDecodeInputs(
        q_nope=q_nope,
        q_pe=q_pe,
        kv_c_normed=kv_c_normed,
        k_pe=k_pe,
        topk_indices=topk_indices,
        q_dcp_replicated=q_dcp_replicated,
        output_gate=output_gate,
        num_tokens=int(q.shape[0]),
    )


def _finalize_decode_output(
    wrapper: Any,
    hidden_states: torch.Tensor,
    attn_out: torch.Tensor,
    output_gate: torch.Tensor | None,
) -> torch.Tensor:
    if output_gate is not None:
        attn_out *= output_gate.sigmoid()
    elif wrapper.g_proj is not None:
        attn_out *= wrapper.g_proj(hidden_states)[0].sigmoid()
    return wrapper.o_proj(attn_out)[0]


# ---------------------------------------------------------------------------
# Op builders (all namespaced under pallas::glm_loop_decode_*)
# ---------------------------------------------------------------------------


def _build_dcp_standard_op(
    layer: VllmTPUMLAAttention, *, dcp_size: int, interleave_size: int
):
    """Build Prelude/Coda DCP>1 unified sparse MLA op with T in {32, 48} tuning."""
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    mesh = impl._dcp_mesh
    assert mesh is not None
    config = cast("VllmConfig | None", get_vllm_model_wrapper_context().vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    topk_cap = envs.TPU_DCP_MLA_TOPK_CAP  # experimental-env-read: topk cap
    topk_cap_chunk = (
        envs.TPU_DCP_MLA_TOPK_CAP_CHUNK  # experimental-env-read: topk chunk
    )
    chunk_override = envs.TPU_SPARSE_MLA_CHUNK_TOKENS  # experimental-env-read: chunk
    split_q_override = envs.TPU_MLA_SPARSE_SPLIT_Q  # experimental-env-read: split q
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)

    def core(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        local_topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        (unified_spec,) = layer.mla_kv_spec
        return sparse_mla_dcp_standard_unified(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache_u,
            local_topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            mesh,
            unified_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
            topk_cap=topk_cap,
            topk_cap_chunk=topk_cap_chunk,
            chunk_tokens_override=chunk_override,
            split_q=split_q_override,
        )

    layer_id = layer.layer_name.replace(".", "_")
    op = pcp_streaming_jax_op(
        f"pallas::glm_loop_decode_dcp_attn_u_{layer_id}",
        core,
        donate_argnums=(0,),
        mesh=mesh,
        input_partition_specs=_DCP_EXPORT_INPUT_SPECS,
        output_partition_specs=_DCP_ATTN_OUTPUT_SPECS,
    )

    def _fake(kv_cache_u, ql_nope, *rest, **kw):
        del rest, kw
        return (
            torch.empty_like(kv_cache_u),
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )

    op.register_fake(_fake)

    def attn_impl(
        unified_cache: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        local_topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_unified, outputs, lse = op(
            unified_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            local_topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        unified_cache.copy_(new_unified)
        return outputs, lse

    return attn_impl


def _build_single_export_op(layer: VllmTPUMLAAttention):
    """Build Cycle-0 DCP=1 unified sparse MLA op exporting 8-slot gathered KV."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    chunk_override = envs.TPU_SPARSE_MLA_CHUNK_TOKENS  # experimental-env-read: chunk
    split_q_override = envs.TPU_MLA_SPARSE_SPLIT_Q  # experimental-env-read: split q
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)

    def core(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, ...]:
        (unified_spec,) = layer.mla_kv_spec
        new_kv, out, nope_slots, rope_slots, kv_lens = (
            sparse_mla_export_gathered_unified(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_u,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                chunk_tokens_override=chunk_override,
                split_q=split_q_override,
            )
        )
        return new_kv, out, *nope_slots, *rope_slots, kv_lens

    layer_id = layer.layer_name.replace(".", "_")
    op = pallas.jax_op(
        f"pallas::glm_loop_decode_export_u_{layer_id}",
        core,
        donate_argnums=(0,),
    )

    def _fake(kv_cache_u, ql_nope, q_pe, kv_c_normed, k_pe, topk_indices, *rest, **kw):
        del q_pe, kv_c_normed, k_pe, rest, kw
        num_tokens = ql_nope.size(0)
        topk = topk_indices.size(1)
        out_shape = (num_tokens, layer.num_heads, layer.kv_lora_rank)
        nope_slots = tuple(
            kv_cache_u.new_empty((num_tokens, topk // 8, 128)) for _ in range(8)
        )
        rope_slots = tuple(
            kv_cache_u.new_empty((num_tokens, topk // 32, 128)) for _ in range(8)
        )
        return (
            torch.empty_like(kv_cache_u),
            ql_nope.new_empty(out_shape),
            *nope_slots,
            *rope_slots,
            topk_indices.new_empty((num_tokens,), dtype=torch.int32),
        )

    op.register_fake(_fake)

    def export_impl(
        unified_cache: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> tuple[torch.Tensor, EphemeralGkv]:
        res = op(
            unified_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        new_unified = res[0]
        outputs = res[1]
        nope_slots = tuple(res[2:10])
        rope_slots = tuple(res[10:18])
        kv_lens = res[18]
        unified_cache.copy_(new_unified)
        return outputs, EphemeralGkv(nope=nope_slots, rope=rope_slots, kv_lens=kv_lens)

    return export_impl


def _build_dcp_export_op(
    layer: VllmTPUMLAAttention, *, dcp_size: int, interleave_size: int
):
    """Build Cycle-0 DCP>1 unified sparse MLA op exporting rank-local GKV."""
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    mesh = impl._dcp_mesh
    assert mesh is not None
    config = cast("VllmConfig | None", get_vllm_model_wrapper_context().vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    has_topk_cap = bool(envs.TPU_DCP_MLA_TOPK_CAP)  # experimental-env-read: topk cap
    chunk_override = envs.TPU_SPARSE_MLA_CHUNK_TOKENS  # experimental-env-read: chunk
    split_q_override = envs.TPU_MLA_SPARSE_SPLIT_Q  # experimental-env-read: split q
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)

    def core(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        local_topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        (unified_spec,) = layer.mla_kv_spec
        return sparse_mla_dcp_export_gathered_unified(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache_u,
            local_topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            mesh,
            unified_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            dcp_size=dcp_size,
            interleave_size=interleave_size,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
            has_topk_cap=has_topk_cap,
            chunk_tokens_override=chunk_override,
            split_q=split_q_override,
        )

    layer_id = layer.layer_name.replace(".", "_")
    op = pcp_streaming_jax_op(
        f"pallas::glm_loop_decode_dcp_export_u_{layer_id}",
        core,
        donate_argnums=(0,),
        mesh=mesh,
        input_partition_specs=_DCP_EXPORT_INPUT_SPECS,
        output_partition_specs=_DCP_EXPORT_OUTPUT_SPECS,
    )

    def _fake(
        kv_cache_u, ql_nope, q_pe, kv_c_normed, k_pe, local_topk_indices, *rest, **kw
    ):
        del q_pe, kv_c_normed, k_pe, rest, kw
        num_tokens = ql_nope.size(0)
        topk = local_topk_indices.size(1)
        return (
            torch.empty_like(kv_cache_u),
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            kv_cache_u.new_empty((num_tokens, topk, 128)),
            kv_cache_u.new_empty((num_tokens, topk // 4, 128)),
            local_topk_indices.new_empty((num_tokens,), dtype=torch.int32),
        )

    op.register_fake(_fake)

    def export_impl(
        unified_cache: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        local_topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, EphemeralGkv]:
        new_unified, outputs, lse, g_nope, g_rope, kv_lens = op(
            unified_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            local_topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        unified_cache.copy_(new_unified)
        return outputs, lse, EphemeralGkv(nope=g_nope, rope=g_rope, kv_lens=kv_lens)

    return export_impl


def _build_dual_bank_decode_op(
    layer: "DecodeDCPCycle1MLAAttention",
    *,
    window_size: int,
    dcp_size: int,
    dcp_window_split: bool,
):
    """Build Cycle-1 single-softmax fused dual-bank op (direct GKV, DCP > 1)."""
    vllm_context = get_vllm_model_wrapper_context()
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    use_fast_rows = bool(
        dcp_size == 2
        and not envs.TPU_DCP_MLA_TOPK_CAP  # experimental-env-read: topk cap
    )
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)

    def core(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        g_nope: jax.Array,
        g_rope: jax.Array,
        raw_kv_lens: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        include_window: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        (unified_spec,) = layer.mla_kv_spec
        return sparse_mla_dual_bank_decode_from_gathered_kv(
            kv_cache_u,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            g_nope,
            g_rope,
            raw_kv_lens,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            include_window,
            vllm_context.mesh,
            unified_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            window_size=window_size,
            dcp_size=dcp_size,
            use_fast_rows=use_fast_rows,
            dcp_window_split=dcp_window_split,
        )

    layer_id = layer.layer_name.replace(".", "_")
    op = pallas.jax_op(
        f"pallas::glm_loop_decode_dual_bank_u_{layer_id}",
        core,
        donate_argnums=(0,),
    )
    op.register_fake(
        lambda kv_cache_u, ql_nope, *rest, **kw: (
            torch.empty_like(kv_cache_u),
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )

    def impl_fn(
        unified_cache: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        g_nope: torch.Tensor,
        g_rope: torch.Tensor,
        raw_kv_lens: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
        include_window: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_u, out, lse = op(
            unified_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            g_nope,
            g_rope,
            raw_kv_lens,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            include_window,
        )
        unified_cache.copy_(new_u)
        return out, lse

    return impl_fn


def _build_dual_bank_decode_slots_op(
    layer: "DecodeDCPCycle1MLAAttention", *, window_size: int
):
    """Build Cycle-1 single-softmax fused dual-bank op (8-slot GKV, DCP == 1)."""
    vllm_context = get_vllm_model_wrapper_context()
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)

    def core(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        gn0: jax.Array,
        gn1: jax.Array,
        gn2: jax.Array,
        gn3: jax.Array,
        gn4: jax.Array,
        gn5: jax.Array,
        gn6: jax.Array,
        gn7: jax.Array,
        gr0: jax.Array,
        gr1: jax.Array,
        gr2: jax.Array,
        gr3: jax.Array,
        gr4: jax.Array,
        gr5: jax.Array,
        gr6: jax.Array,
        gr7: jax.Array,
        raw_kv_lens: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        include_window: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        (unified_spec,) = layer.mla_kv_spec
        return sparse_mla_dual_bank_decode_from_gathered_kv(
            kv_cache_u,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
            (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
            raw_kv_lens,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            include_window,
            vllm_context.mesh,
            unified_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            window_size=window_size,
            dcp_size=1,
            use_fast_rows=False,
            dcp_window_split=False,
        )

    layer_id = layer.layer_name.replace(".", "_")
    op = pallas.jax_op(
        f"pallas::glm_loop_decode_dual_bank_slots_u_{layer_id}",
        core,
        donate_argnums=(0,),
    )
    op.register_fake(
        lambda kv_cache_u, ql_nope, *rest, **kw: (
            torch.empty_like(kv_cache_u),
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )

    def impl_fn(
        unified_cache: torch.Tensor,
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        *rest: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_u, out, lse = op(unified_cache, ql_nope, q_pe, kv_c_normed, k_pe, *rest)
        unified_cache.copy_(new_u)
        return out, lse

    return impl_fn


def _build_gathered_prefix_lse_op(
    layer: "DecodeDCPCycle1MLAAttention", *, dcp_size: int, interleave_size: int
):
    """Build Cycle-1 Bank A op reading ephemeral gathered KV (fallback for T > 64)."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    has_topk_cap = bool(envs.TPU_DCP_MLA_TOPK_CAP)  # experimental-env-read: topk cap
    chunk_override = envs.TPU_SPARSE_MLA_CHUNK_TOKENS  # experimental-env-read: chunk
    split_q_override = envs.TPU_MLA_SPARSE_SPLIT_Q  # experimental-env-read: split q
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    source_layer = layer.source_mla
    k_scale = None
    if source_layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(source_layer)
    layer_id = layer.layer_name.replace(".", "_")

    if dcp_size > 1:
        mesh = impl._dcp_mesh
        assert mesh is not None

        def core_dcp(
            ql_nope: jax.Array,
            q_pe: jax.Array,
            gathered_nope: jax.Array,
            gathered_rope: jax.Array,
            raw_kv_lens: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return sparse_mla_dcp_from_gathered_kv(
                ql_nope,
                q_pe,
                gathered_nope,
                gathered_rope,
                raw_kv_lens,
                query_start_loc,
                request_distribution,
                mesh,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                has_topk_cap=has_topk_cap,
                chunk_tokens_override=chunk_override,
                split_q=split_q_override,
            )

        op = pcp_streaming_jax_op(
            f"pallas::glm_loop_decode_dcp_gathered_prefix_u_{layer_id}",
            core_dcp,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=_DCP_GATHERED_INPUT_SPECS,
            output_partition_specs=_DCP_GATHERED_OUTPUT_SPECS,
        )
        op.register_fake(
            lambda ql_nope, *rest, **kw: (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )
        )
        return op

    def core_single(
        ql_nope: jax.Array,
        q_pe: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
        gn0: jax.Array,
        gn1: jax.Array,
        gn2: jax.Array,
        gn3: jax.Array,
        gn4: jax.Array,
        gn5: jax.Array,
        gn6: jax.Array,
        gn7: jax.Array,
        gr0: jax.Array,
        gr1: jax.Array,
        gr2: jax.Array,
        gr3: jax.Array,
        gr4: jax.Array,
        gr5: jax.Array,
        gr6: jax.Array,
        gr7: jax.Array,
        raw_kv_lens: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return sparse_mla_from_gathered_kv(
            ql_nope,
            q_pe,
            (gn0, gn1, gn2, gn3, gn4, gn5, gn6, gn7),
            (gr0, gr1, gr2, gr3, gr4, gr5, gr6, gr7),
            raw_kv_lens,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
            preserve_q=True,
            chunk_tokens_override=chunk_override,
            split_q=split_q_override,
        )

    op = pallas.jax_op(
        f"pallas::glm_loop_decode_gathered_prefix_u_{layer_id}",
        core_single,
        donate_argnums=None,
    )
    op.register_fake(
        lambda ql_nope, *rest, **kw: (
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )
    return op


def _build_prefix_read_lse_op(
    layer: "DecodeDCPCycle1MLAAttention", *, dcp_size: int, interleave_size: int
):
    """Build Cycle-1 read-only Bank A op over Cycle-0's KV cache (T > 160 fallback)."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    tune_glm52 = _use_glm52_sparse_mla(config)
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    source_layer = layer.source_mla
    k_scale = None
    if source_layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(source_layer)
    layer_id = layer.layer_name.replace(".", "_")

    if dcp_size > 1:
        mesh = impl._dcp_mesh
        assert mesh is not None
        topk_cap = envs.TPU_DCP_MLA_TOPK_CAP  # experimental-env-read: topk cap
        topk_cap_chunk = (
            envs.TPU_DCP_MLA_TOPK_CAP_CHUNK  # experimental-env-read: topk chunk
        )

        def core_dcp_u(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            local_topk_indices: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            (unified_spec,) = source_layer.mla_kv_spec
            out, lse = sparse_mla_attention_dcp_unified(
                ql_nope,
                q_pe,
                None,
                None,
                kv_cache_u,
                local_topk_indices,
                None,
                block_tables,
                query_start_loc,
                request_distribution,
                mesh,
                unified_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                dcp_size=dcp_size,
                interleave_size=interleave_size,
                sparsecore_gather_ring=gather_ring,
                tune_glm52=tune_glm52,
                skip_kv_update=True,
            )
            return out, lse

        u_op = pcp_streaming_jax_op(
            f"pallas::glm_loop_decode_dcp_prefix_read_u_{layer_id}",
            core_dcp_u,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=_DCP_PREFIX_READ_U_INPUT_SPECS,
            output_partition_specs=_DCP_GATHERED_OUTPUT_SPECS,
        )
        u_op.register_fake(
            lambda kv_cache_u, ql_nope, *rest, **kw: (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )
        )

        def core_dcp_split(
            kv_cache_nope: jax.Array,
            kv_cache_rope: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            local_topk_indices: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            nope_spec, rope_spec = cast(
                "tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec]",
                source_layer.mla_kv_spec,
            )
            return dual_bank_prefix_read_lse(
                ql_nope,
                q_pe,
                kv_cache_nope,
                kv_cache_rope,
                local_topk_indices,
                block_tables,
                query_start_loc,
                request_distribution,
                mesh,
                nope_spec,
                rope_spec,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                dcp_size=dcp_size,
                topk_cap=topk_cap,
                topk_cap_chunk=topk_cap_chunk,
            )

        split_op = pcp_streaming_jax_op(
            f"pallas::glm_loop_decode_dcp_prefix_read_split_{layer_id}",
            core_dcp_split,
            donate_argnums=None,
            mesh=mesh,
            input_partition_specs=_DCP_PREFIX_READ_SPLIT_INPUT_SPECS,
            output_partition_specs=_DCP_GATHERED_OUTPUT_SPECS,
        )
        split_op.register_fake(
            lambda kv_nope, kv_rope, ql_nope, *rest, **kw: (
                torch.empty_like(ql_nope),
                ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
            )
        )

        def call_dcp(
            source_kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
            ql_nope: torch.Tensor,
            q_pe: torch.Tensor,
            local_topk_indices: torch.Tensor,
            seq_lens: torch.Tensor,
            block_tables: torch.Tensor,
            query_start_loc: torch.Tensor,
            request_distribution: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del seq_lens
            if len(source_kv_cache) == 1:
                return u_op(
                    source_kv_cache[0],
                    ql_nope,
                    q_pe,
                    local_topk_indices,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                )
            return split_op(
                source_kv_cache[0],
                source_kv_cache[1],
                ql_nope,
                q_pe,
                local_topk_indices,
                block_tables,
                query_start_loc,
                request_distribution,
            )

        return call_dcp

    def core_single_u(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        topk_indices: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        (unified_spec,) = source_layer.mla_kv_spec
        out, lse = sparse_mla_attention_unified(
            ql_nope,
            q_pe,
            None,
            None,
            kv_cache_u,
            topk_indices,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            unified_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            tune_glm52=tune_glm52,
            skip_kv_update=True,
            return_lse=True,
        )
        return out, lse

    u_op_s = pallas.jax_op(
        f"pallas::glm_loop_decode_prefix_read_u_{layer_id}",
        core_single_u,
        donate_argnums=None,
    )
    u_op_s.register_fake(
        lambda kv_cache_u, ql_nope, *rest, **kw: (
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )

    def core_single_split(
        kv_cache_nope: jax.Array,
        kv_cache_rope: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        topk_indices: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        nope_spec, rope_spec = cast(
            "tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec]",
            source_layer.mla_kv_spec,
        )
        return dual_bank_prefix_read_lse(
            ql_nope,
            q_pe,
            kv_cache_nope,
            kv_cache_rope,
            topk_indices,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            nope_spec,
            rope_spec,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            dcp_size=1,
        )

    split_op_s = pallas.jax_op(
        f"pallas::glm_loop_decode_prefix_read_split_{layer_id}",
        core_single_split,
        donate_argnums=None,
    )
    split_op_s.register_fake(
        lambda kv_nope, kv_rope, ql_nope, *rest, **kw: (
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )

    def call_single(
        source_kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(source_kv_cache) == 1:
            return u_op_s(
                source_kv_cache[0],
                ql_nope,
                q_pe,
                topk_indices,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )
        return split_op_s(
            source_kv_cache[0],
            source_kv_cache[1],
            ql_nope,
            q_pe,
            topk_indices,
            block_tables,
            query_start_loc,
            request_distribution,
        )

    return call_single


def _build_window_lse_op(
    layer: "DecodeDCPCycle1MLAAttention", *, window_size: int, dcp_size: int
):
    """Build Cycle-1 Bank B causal sliding-window op (unified + split fallback)."""
    vllm_context = get_vllm_model_wrapper_context()
    config = cast("VllmConfig | None", vllm_context.vllm_config)
    gather_ring = sparse_mla_sc_gather_ring(config)
    impl = cast(PallasMLAttentionBackendImpl, layer.impl)
    k_scale = None
    if layer.kv_cache_quantized_dtype is not None:
        _, k_scale, _ = impl._get_kv_scales(layer)
    parallel = getattr(config, "parallel_config", None)
    model = getattr(config, "model_config", None)
    text = getattr(model, "hf_text_config", None)
    use_compact = bool(
        dcp_size == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(text, "model_type", None) in ("glm_loop", "glm_loop_text")
        and getattr(text, "loop_cycles", None) == 2
        and window_size == 128
        and gather_ring
        and envs.TPU_MLA_SPARSE_SPLIT_Q is not False  # experimental-env-read: compact
        and envs.TPU_SPARSE_MLA_CHUNK_TOKENS is None  # experimental-env-read: compact
    )
    layer_id = layer.layer_name.replace(".", "_")

    def core_u(
        kv_cache_u: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        (unified_spec,) = layer.mla_kv_spec
        new_kv, out, lse = dual_bank_window_compact_unified(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache_u,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            unified_spec,
            window_size=window_size,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
            allow_compact_window=use_compact,
            prior=None,
            return_lse=True,
        )
        return new_kv, out, lse

    u_op = pallas.jax_op(
        f"pallas::glm_loop_decode_window_lse_u_{layer_id}",
        core_u,
        donate_argnums=(0,),
    )
    u_op.register_fake(
        lambda kv_cache_u, ql_nope, *rest, **kw: (
            torch.empty_like(kv_cache_u),
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )

    def core_split(
        kv_cache_nope: jax.Array,
        kv_cache_rope: jax.Array,
        ql_nope: jax.Array,
        q_pe: jax.Array,
        kv_c_normed: jax.Array,
        k_pe: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        request_distribution: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        nope_spec, rope_spec = cast(
            "tuple[SparseMLAKVCacheSpec, SparseMLAKVCacheSpec]",
            layer.mla_kv_spec,
        )
        return dual_bank_window_lse(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            kv_cache_nope,
            kv_cache_rope,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
            vllm_context.mesh,
            nope_spec,
            rope_spec,
            window_size=window_size,
            sm_scale=layer.scale,
            k_scale=k_scale,
            sparsecore_gather_ring=gather_ring,
        )

    split_op = pallas.jax_op(
        f"pallas::glm_loop_decode_window_lse_split_{layer_id}",
        core_split,
        donate_argnums=(0, 1),
    )
    split_op.register_fake(
        lambda kv_nope, kv_rope, ql_nope, *rest, **kw: (
            torch.empty_like(kv_nope),
            torch.empty_like(kv_rope),
            torch.empty_like(ql_nope),
            ql_nope.new_empty(ql_nope.shape[:2], dtype=torch.float32),
        )
    )

    u_prior_op = None
    if dcp_size == 1:

        def core_u_prior(
            kv_cache_u: jax.Array,
            ql_nope: jax.Array,
            q_pe: jax.Array,
            kv_c_normed: jax.Array,
            k_pe: jax.Array,
            seq_lens: jax.Array,
            block_tables: jax.Array,
            query_start_loc: jax.Array,
            request_distribution: jax.Array,
            prior_out: jax.Array,
            prior_lse: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            (unified_spec,) = layer.mla_kv_spec
            new_kv, out = dual_bank_window_compact_unified(
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                kv_cache_u,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
                vllm_context.mesh,
                unified_spec,
                window_size=window_size,
                sm_scale=layer.scale,
                k_scale=k_scale,
                sparsecore_gather_ring=gather_ring,
                allow_compact_window=use_compact,
                prior=(prior_out, prior_lse),
                return_lse=False,
            )
            return new_kv, out

        u_prior_op = pallas.jax_op(
            f"pallas::glm_loop_decode_window_prior_u_{layer_id}",
            core_u_prior,
            donate_argnums=(0,),
        )
        u_prior_op.register_fake(
            lambda kv_cache_u, ql_nope, *rest, **kw: (
                torch.empty_like(kv_cache_u),
                torch.empty_like(ql_nope),
            )
        )

    def impl_fn(
        kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_distribution: torch.Tensor,
        *,
        prior: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if len(kv_cache) == 1:
            (unified_cache,) = kv_cache
            if prior is not None and u_prior_op is not None:
                new_u, out = u_prior_op(
                    unified_cache,
                    ql_nope,
                    q_pe,
                    kv_c_normed,
                    k_pe,
                    seq_lens,
                    block_tables,
                    query_start_loc,
                    request_distribution,
                    prior[0],
                    prior[1],
                )
                unified_cache.copy_(new_u)
                return out, None
            new_u, out, lse = u_op(
                unified_cache,
                ql_nope,
                q_pe,
                kv_c_normed,
                k_pe,
                seq_lens,
                block_tables,
                query_start_loc,
                request_distribution,
            )
            unified_cache.copy_(new_u)
            if prior is not None:
                return merge_attn_lse_pair(prior[0], prior[1], out, lse)
            return out, lse

        nope_cache, rope_cache = kv_cache
        new_nope, new_rope, out, lse = split_op(
            nope_cache,
            rope_cache,
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            seq_lens,
            block_tables,
            query_start_loc,
            request_distribution,
        )
        nope_cache.copy_(new_nope)
        rope_cache.copy_(new_rope)
        if prior is not None:
            return merge_attn_lse_pair(prior[0], prior[1], out, lse)
        return out, lse

    return impl_fn


# ---------------------------------------------------------------------------
# Standard (Prelude/Coda), Cycle-0 & Cycle-1 Decode MLA attention classes
# ---------------------------------------------------------------------------


class DecodeDCPStandardMLAAttention(VllmTPUMLAAttention):
    """Prelude/Coda Decode MLA core with T in {32, 48} DCP2 tuning and
    optional pre-split FP8 ``q_a_proj``/``kv_a_proj`` for Shared-Indexer SC
    gather hoisting."""

    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset()
    _decode_dcp_attn_op: Any
    _fused_qkv_a_ref: _FusedQkvARef | None
    _split_qkv_a_proj: _SplitFp8QkvAProj | None

    @classmethod
    def bind(
        cls,
        mla_attn: VllmTPUMLAAttention,
        *,
        fused_qkv_a_proj: Any = None,
        q_lora_rank: int | None = None,
        is_shared_indexer: bool = False,
    ) -> "DecodeDCPStandardMLAAttention":
        mla_attn.__class__ = cls
        bound = cast("DecodeDCPStandardMLAAttention", mla_attn)
        bound._decode_dcp_attn_op = None
        bound._fused_qkv_a_ref = (
            _FusedQkvARef(fused_qkv_a_proj, int(q_lora_rank))
            if is_shared_indexer
            and fused_qkv_a_proj is not None
            and q_lora_rank is not None
            else None
        )
        bound._split_qkv_a_proj = None
        return bound

    def _init_split_qkv_a_proj(self) -> None:
        ref = self._fused_qkv_a_ref
        if ref is None or self._split_qkv_a_proj is not None:
            return
        split_mod, reason = _SplitFp8QkvAProj.try_build_from_fused_with_reason(
            ref.linear, ref.q_lora_rank
        )
        self._split_qkv_a_proj = split_mod
        if split_mod is not None:
            logger.info_once(
                "Pre-split FP8 fused_qkv_a_proj for Shared-Indexer Decode SC "
                "gather hoisting (q_lora=%d).",
                ref.q_lora_rank,
            )
        else:
            logger.warning_once(
                "Shared-Indexer Decode SC gather hoisting skipped on %s: %s",
                self.layer_name,
                reason,
            )

    def process_weights_after_loading(self) -> None:
        if getattr(self, "_tpu_mla_weights_processed", False):
            return
        super().process_weights_after_loading()
        self._init_split_qkv_a_proj()
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = getattr(impl, "dcp_size", 1)
        if dcp_size > 1:
            self._decode_dcp_attn_op = _build_dcp_standard_op(
                self, dcp_size=dcp_size, interleave_size=impl.dcp_interleave_size
            )
        else:
            self._decode_dcp_attn_op = None

    def forward(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        topk_indices: torch.Tensor | None = None,
        q_dcp_replicated: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            return empty_cache_probe_output(self, q[0], output)

        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = getattr(impl, "dcp_size", 1)
        can_use_decode_dcp = (
            dcp_size > 1
            and self._decode_dcp_attn_op is not None
            and topk_indices is not None
            and isinstance(kv_cache, (tuple, list))
            and len(kv_cache) == 1
        )
        if not can_use_decode_dcp:
            return super().forward(
                q,
                kv_c_normed,
                k_pe,
                output=output,
                topk_indices=topk_indices,
                q_dcp_replicated=q_dcp_replicated,
                **kwargs,
            )

        assert topk_indices is not None
        use_qrep = q_dcp_replicated is not None
        q_nope, q_pe = q_dcp_replicated if use_qrep else q
        input_dtype = q_nope.dtype
        attn_heads = q_nope.shape[-2]

        ql_nope = project_q_nope(self, q_nope, use_qrep=use_qrep)
        ql_nope_flat = ql_nope.view(-1, attn_heads, self.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, self.qk_rope_head_dim)
        kv_c_normed_flat, k_pe_flat = impl._quantized_kv_latents(
            self, kv_c_normed, k_pe
        )
        ql_nope_dcp, q_pe_dcp = gather_dcp_queries(
            ql_nope_flat,
            q_pe_flat,
            self.kv_lora_rank,
            use_qrep=use_qrep,
            spans_pcp=impl.pcp_kv_gather,
        )
        partial, lse = self._decode_dcp_attn_op(
            kv_cache[0],
            ql_nope_dcp,
            q_pe_dcp,
            kv_c_normed_flat,
            k_pe_flat,
            topk_indices,
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
        outputs = merge_dcp_decode_outputs(
            partial,
            lse,
            is_backbone=(vllm_compilation_backends.model_tag == "backbone"),
            spans_pcp=impl.pcp_kv_gather,
        )
        return project_out(self, outputs, input_dtype, output)


class DecodeDCPCycle0MLAAttention(DecodeDCPStandardMLAAttention):
    """Cycle-0 Decode MLA core exporting SSA ``EphemeralGkv`` without side channels."""

    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset()
    _decode_export_op: Any
    _decode_dcp_export_op: Any

    @classmethod
    def bind(
        cls,
        mla_attn: VllmTPUMLAAttention,
        *,
        fused_qkv_a_proj: Any = None,
        q_lora_rank: int | None = None,
        is_shared_indexer: bool = False,
    ) -> "DecodeDCPCycle0MLAAttention":
        bound = cast(
            "DecodeDCPCycle0MLAAttention",
            super().bind(
                mla_attn,
                fused_qkv_a_proj=fused_qkv_a_proj,
                q_lora_rank=q_lora_rank,
                is_shared_indexer=is_shared_indexer,
            ),
        )
        bound._decode_export_op = None
        bound._decode_dcp_export_op = None
        return bound

    def process_weights_after_loading(self) -> None:
        if getattr(self, "_tpu_mla_weights_processed", False):
            return
        super().process_weights_after_loading()
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = getattr(impl, "dcp_size", 1)
        if dcp_size > 1:
            self._decode_dcp_export_op = _build_dcp_export_op(
                self, dcp_size=dcp_size, interleave_size=impl.dcp_interleave_size
            )
            self._decode_export_op = None
        else:
            self._decode_export_op = _build_single_export_op(self)
            self._decode_dcp_export_op = None

    def forward_export_gkv(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        topk_indices: torch.Tensor | None = None,
        q_dcp_replicated: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, EphemeralGkv | None]:
        """Run Cycle-0 attention and return ``(attn_out, EphemeralGkv | None)``."""
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            return empty_cache_probe_output(self, q[0], output), None

        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = getattr(impl, "dcp_size", 1)
        use_qrep = dcp_size > 1 and q_dcp_replicated is not None
        q_nope, q_pe = q_dcp_replicated if use_qrep else q
        input_dtype = q_nope.dtype
        attn_heads = q_nope.shape[-2]

        can_export = (
            topk_indices is not None
            and isinstance(kv_cache, (tuple, list))
            and len(kv_cache) == 1
            and q_nope.shape[0] % 8 == 0
            and topk_indices.shape[1] % 32 == 0
        )
        if not can_export:
            out = super().forward(
                q,
                kv_c_normed,
                k_pe,
                output=output,
                topk_indices=topk_indices,
                q_dcp_replicated=q_dcp_replicated,
            )
            return out, None

        assert topk_indices is not None
        ql_nope = project_q_nope(self, q_nope, use_qrep=use_qrep)
        ql_nope_flat = ql_nope.view(-1, attn_heads, self.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, self.qk_rope_head_dim)
        kv_c_normed_flat, k_pe_flat = impl._quantized_kv_latents(
            self, kv_c_normed, k_pe
        )

        if dcp_size > 1:
            assert self._decode_dcp_export_op is not None, (
                "DecodeDCPCycle0MLAAttention._decode_dcp_export_op was never built; "
                "`process_weights_after_loading` must run first."
            )
            ql_nope_dcp, q_pe_dcp = gather_dcp_queries(
                ql_nope_flat,
                q_pe_flat,
                self.kv_lora_rank,
                use_qrep=use_qrep,
                spans_pcp=impl.pcp_kv_gather,
            )
            partial, lse, ephemeral_gkv = self._decode_dcp_export_op(
                kv_cache[0],
                ql_nope_dcp,
                q_pe_dcp,
                kv_c_normed_flat,
                k_pe_flat,
                topk_indices,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
            )
            outputs = merge_dcp_decode_outputs(
                partial,
                lse,
                is_backbone=(vllm_compilation_backends.model_tag == "backbone"),
                spans_pcp=impl.pcp_kv_gather,
            )
            return project_out(self, outputs, input_dtype, output), ephemeral_gkv

        if self._decode_export_op is None:
            self._decode_export_op = _build_single_export_op(self)
        outputs, ephemeral_gkv = self._decode_export_op(
            kv_cache[0],
            ql_nope_flat,
            q_pe_flat,
            kv_c_normed_flat,
            k_pe_flat,
            topk_indices,
            attn_metadata.seq_lens,
            attn_metadata.block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
        return project_out(self, outputs, input_dtype, output), ephemeral_gkv


class DecodeDCPCycle1MLAAttention(VllmTPUMLAAttention):
    """Cycle-1 Decode MLA core consuming explicit SSA ``EphemeralGkv``."""

    supported_pcp_sharding_plans: ClassVar[frozenset[PcpShardingPlanName]] = frozenset()
    loop_source_layer_name: str | None
    loop_swa_window: int | None
    dcp_sharded: bool
    _source_mla_ref: _SourceMlaRef
    _fused_dual_bank: bool
    _dcp_window_split: bool
    _decode_dual_bank_op: Any
    _decode_dual_bank_slots_op: Any
    _decode_gathered_prefix_op: Any
    _decode_prefix_read_op: Any
    _decode_window_lse_op: Any
    _always_include_window: torch.Tensor | None
    _dcp_is_rank0: torch.Tensor | None

    @property
    def source_mla(self) -> VllmTPUMLAAttention:
        return self._source_mla_ref.mla

    @classmethod
    def bind(
        cls,
        mla_attn: VllmTPUMLAAttention,
        *,
        source_mla: VllmTPUMLAAttention,
        window_size: int,
        swa_kv_cache: bool,
        dcp_sharded: bool,
        fused_dual_bank: bool = True,
        dcp_window_split: bool = True,
    ) -> "DecodeDCPCycle1MLAAttention":
        mla_attn.__class__ = cls
        bound = cast("DecodeDCPCycle1MLAAttention", mla_attn)
        bound.loop_source_layer_name = source_mla.layer_name
        bound._source_mla_ref = _SourceMlaRef(source_mla)
        bound.loop_swa_window = window_size
        bound.sliding_window = window_size if swa_kv_cache else None
        bound.dcp_sharded = dcp_sharded
        bound._fused_dual_bank = bool(fused_dual_bank)
        bound._dcp_window_split = bool(dcp_window_split)
        bound._decode_dual_bank_op = None
        bound._decode_dual_bank_slots_op = None
        bound._decode_gathered_prefix_op = None
        bound._decode_prefix_read_op = None
        bound._decode_window_lse_op = None
        bound.register_buffer("_always_include_window", None, persistent=False)
        bound.register_buffer("_dcp_is_rank0", None, persistent=False)
        return bound

    def process_weights_after_loading(self) -> None:
        if getattr(self, "_tpu_mla_weights_processed", False):
            return
        source_mla = self.source_mla
        if (
            not hasattr(source_mla, "W_UK_T")
            and not getattr(source_mla, "_tpu_mla_weights_processed", False)
            and hasattr(source_mla, "kv_b_proj")
        ):
            source_mla.process_weights_after_loading()
        self.W_UK_T = source_mla.W_UK_T
        self.W_UV = source_mla.W_UV
        for attr in (
            "W_UK_T_scale",
            "W_UV_scale",
            "W_UK_T_dcp_qrep",
            "W_UK_T_dcp_qrep_scale",
            "_q_scale",
            "_q_scale_float",
            "_k_scale",
            "_k_scale_float",
            "_v_scale",
            "_v_scale_float",
        ):
            if hasattr(source_mla, attr):
                setattr(self, attr, getattr(source_mla, attr))

        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = getattr(impl, "dcp_size", 1)
        window_size = int(self.loop_swa_window or 128)
        dcp_window_split = self._dcp_window_split and bool(
            envs.TPU_GLM_LOOP_DCP_WINDOW_SPLIT  # experimental-env-read: window split
        )

        self.register_buffer(
            "_always_include_window",
            torch.tensor(True, dtype=torch.bool, device=self.W_UK_T.device),
            persistent=False,
        )
        if dcp_size > 1:
            self.register_buffer(
                "_dcp_is_rank0",
                make_dcp_is_rank0_buffer(self.W_UK_T.device),
                persistent=False,
            )
            self._decode_dual_bank_op = _build_dual_bank_decode_op(
                self,
                window_size=window_size,
                dcp_size=dcp_size,
                dcp_window_split=dcp_window_split,
            )
            self._decode_dual_bank_slots_op = None
        else:
            self._decode_dual_bank_op = None
            self._decode_dual_bank_slots_op = _build_dual_bank_decode_slots_op(
                self, window_size=window_size
            )

        self._decode_gathered_prefix_op = _build_gathered_prefix_lse_op(
            self, dcp_size=dcp_size, interleave_size=impl.dcp_interleave_size
        )
        self._decode_prefix_read_op = _build_prefix_read_lse_op(
            self, dcp_size=dcp_size, interleave_size=impl.dcp_interleave_size
        )
        self._decode_window_lse_op = _build_window_lse_op(
            self, window_size=window_size, dcp_size=dcp_size
        )
        self._tpu_mla_weights_processed = True

    def _can_use_fused_dual_bank_decode(
        self,
        kv_cache: tuple[torch.Tensor, ...] | list[torch.Tensor],
        ql_nope: torch.Tensor,
        q_pe: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> bool:
        """Static trace-time eligibility check for single-softmax fused Dual-Bank."""
        window_size = int(self.loop_swa_window or 128)
        fused_env = (
            envs.TPU_GLM_LOOP_FUSED_DECODE_DUAL_BANK  # experimental-env-read: fused
        )
        if (
            not self._fused_dual_bank
            or not fused_env
            or len(kv_cache) != 1
            or window_size <= 0
            or window_size % 64 != 0
            or seq_lens.ndim != 1
            or seq_lens.shape[0] <= 0
            or seq_lens.shape[0] > 16
        ):
            return False
        unified = kv_cache[0]
        if unified.ndim != 3 or unified.shape[2] != 128 or unified.shape[1] % 9 != 0:
            return False
        page_size = unified.shape[1] * 8 // 9
        if page_size < window_size or page_size % 64 != 0:
            return False
        return (
            ql_nope.ndim == 3
            and q_pe.ndim == 3
            and ql_nope.shape[0] <= 64
            and ql_nope.shape[1] % 8 == 0
            and ql_nope.shape[2] == 512
            and q_pe.shape[:2] == ql_nope.shape[:2]
            and q_pe.shape[2] == 64
            and ql_nope.dtype == q_pe.dtype
        )

    def forward(
        self,
        q: tuple[torch.Tensor, torch.Tensor],
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output: torch.Tensor | None = None,
        *,
        prefix_gkv: EphemeralGkv | None = None,
        **kwargs,
    ) -> torch.Tensor:
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if isinstance(kv_cache, torch.Tensor) and kv_cache.numel() == 0:
            return empty_cache_probe_output(self, q[0], output)

        source_metadata, _, source_kv_cache, _ = get_attention_context(
            cast(str, self.loop_source_layer_name)
        )
        impl = cast(PallasMLAttentionBackendImpl, self.impl)
        dcp_size = getattr(impl, "dcp_size", 1)
        q_dcp_replicated = kwargs.get("q_dcp_replicated")
        use_qrep = dcp_size > 1 and q_dcp_replicated is not None
        q_nope, q_pe = q_dcp_replicated if use_qrep else q
        input_dtype = q_nope.dtype
        attn_heads = q_nope.shape[-2]

        ql_nope = project_q_nope(self, q_nope, use_qrep=use_qrep)
        ql_nope_flat = ql_nope.view(-1, attn_heads, self.kv_lora_rank)
        q_pe_flat = q_pe.view(-1, attn_heads, self.qk_rope_head_dim)
        kv_c_normed_flat, k_pe_flat = impl._quantized_kv_latents(
            self, kv_c_normed, k_pe
        )
        assert isinstance(kv_cache, (tuple, list)) and len(kv_cache) in (1, 2)
        is_backbone = vllm_compilation_backends.model_tag == "backbone"

        if dcp_size > 1:
            ql_nope_dcp, q_pe_dcp = gather_dcp_queries(
                ql_nope_flat,
                q_pe_flat,
                self.kv_lora_rank,
                use_qrep=use_qrep,
                spans_pcp=impl.pcp_kv_gather,
            )
            assert self._dcp_is_rank0 is not None, (
                "DecodeDCPCycle1MLAAttention._dcp_is_rank0 must be initialized "
                "in process_weights_after_loading()."
            )
            if (
                prefix_gkv is not None
                and self._decode_dual_bank_op is not None
                and self._can_use_fused_dual_bank_decode(
                    kv_cache, ql_nope_dcp, q_pe_dcp, attn_metadata.seq_lens
                )
            ):
                assert isinstance(prefix_gkv.nope, torch.Tensor)
                assert isinstance(prefix_gkv.rope, torch.Tensor)
                merged_partial, merged_lse = self._decode_dual_bank_op(
                    kv_cache[0],
                    ql_nope_dcp,
                    q_pe_dcp,
                    kv_c_normed_flat,
                    k_pe_flat,
                    prefix_gkv.nope,
                    prefix_gkv.rope,
                    prefix_gkv.kv_lens,
                    attn_metadata.seq_lens,
                    attn_metadata.block_tables,
                    attn_metadata.query_start_loc,
                    attn_metadata.request_distribution,
                    self._dcp_is_rank0,
                )
                outputs = merge_dcp_decode_outputs(
                    merged_partial,
                    merged_lse,
                    is_backbone=is_backbone,
                    spans_pcp=impl.pcp_kv_gather,
                )
                return project_out(self, outputs, input_dtype, output)

            assert self._decode_window_lse_op is not None
            if prefix_gkv is not None:
                assert self._decode_gathered_prefix_op is not None
                assert isinstance(prefix_gkv.nope, torch.Tensor)
                assert isinstance(prefix_gkv.rope, torch.Tensor)
                window_out, window_lse = self._decode_window_lse_op(
                    kv_cache,
                    ql_nope_dcp,
                    q_pe_dcp,
                    kv_c_normed_flat,
                    k_pe_flat,
                    attn_metadata.seq_lens,
                    attn_metadata.block_tables,
                    attn_metadata.query_start_loc,
                    attn_metadata.request_distribution,
                )
                prefix_out, prefix_lse = self._decode_gathered_prefix_op(
                    ql_nope_dcp,
                    q_pe_dcp,
                    prefix_gkv.nope,
                    prefix_gkv.rope,
                    prefix_gkv.kv_lens,
                    source_metadata.query_start_loc,
                    source_metadata.request_distribution,
                )
            else:
                topk_indices = kwargs.get("topk_indices")
                assert topk_indices is not None
                assert self._decode_prefix_read_op is not None
                shared_bank = (
                    len(kv_cache) == len(source_kv_cache)
                    and kv_cache[0] is source_kv_cache[0]
                )
                if shared_bank:
                    window_out, window_lse = self._decode_window_lse_op(
                        kv_cache,
                        ql_nope_dcp,
                        q_pe_dcp,
                        kv_c_normed_flat,
                        k_pe_flat,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                    )
                    prefix_out, prefix_lse = self._decode_prefix_read_op(
                        source_kv_cache,
                        ql_nope_dcp,
                        q_pe_dcp,
                        topk_indices,
                        source_metadata.seq_lens,
                        source_metadata.block_tables,
                        source_metadata.query_start_loc,
                        source_metadata.request_distribution,
                    )
                else:
                    prefix_out, prefix_lse = self._decode_prefix_read_op(
                        source_kv_cache,
                        ql_nope_dcp,
                        q_pe_dcp,
                        topk_indices,
                        source_metadata.seq_lens,
                        source_metadata.block_tables,
                        source_metadata.query_start_loc,
                        source_metadata.request_distribution,
                    )
                    window_out, window_lse = self._decode_window_lse_op(
                        kv_cache,
                        ql_nope_dcp,
                        q_pe_dcp,
                        kv_c_normed_flat,
                        k_pe_flat,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        attn_metadata.query_start_loc,
                        attn_metadata.request_distribution,
                    )
            assert window_lse is not None
            merged_partial, merged_lse = merge_rank0_window_lse(
                self._dcp_is_rank0,
                prefix_out,
                prefix_lse,
                window_out,
                window_lse,
            )
            outputs = merge_dcp_decode_outputs(
                merged_partial,
                merged_lse,
                is_backbone=is_backbone,
                spans_pcp=impl.pcp_kv_gather,
            )
            return project_out(self, outputs, input_dtype, output)

        # DCP == 1 path.
        if (
            prefix_gkv is not None
            and self._decode_dual_bank_slots_op is not None
            and self._can_use_fused_dual_bank_decode(
                kv_cache, ql_nope_flat, q_pe_flat, attn_metadata.seq_lens
            )
        ):
            assert isinstance(prefix_gkv.nope, tuple)
            assert isinstance(prefix_gkv.rope, tuple)
            include_window = self._always_include_window
            if include_window is None:
                include_window = torch.tensor(
                    True, dtype=torch.bool, device=ql_nope_flat.device
                )
            outputs, _ = self._decode_dual_bank_slots_op(
                kv_cache[0],
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                *prefix_gkv.nope,
                *prefix_gkv.rope,
                prefix_gkv.kv_lens,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                include_window,
            )
            return project_out(self, outputs, input_dtype, output)

        if self._decode_window_lse_op is None:
            self._decode_window_lse_op = _build_window_lse_op(
                self, window_size=int(self.loop_swa_window or 128), dcp_size=1
            )

        if prefix_gkv is not None:
            assert isinstance(prefix_gkv.nope, tuple)
            assert isinstance(prefix_gkv.rope, tuple)
            if self._decode_gathered_prefix_op is None:
                self._decode_gathered_prefix_op = _build_gathered_prefix_lse_op(
                    self, dcp_size=1, interleave_size=impl.dcp_interleave_size
                )
            prefix_out, prefix_lse = self._decode_gathered_prefix_op(
                ql_nope_flat,
                q_pe_flat,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
                *prefix_gkv.nope,
                *prefix_gkv.rope,
                prefix_gkv.kv_lens,
            )
            outputs, _ = self._decode_window_lse_op(
                kv_cache,
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                prior=(prefix_out, prefix_lse),
            )
            return project_out(self, outputs, input_dtype, output)

        topk_indices = kwargs.get("topk_indices")
        assert topk_indices is not None
        if self._decode_prefix_read_op is None:
            self._decode_prefix_read_op = _build_prefix_read_lse_op(
                self, dcp_size=1, interleave_size=impl.dcp_interleave_size
            )
        shared_bank = (
            len(kv_cache) == len(source_kv_cache) and kv_cache[0] is source_kv_cache[0]
        )
        if shared_bank:
            window_out, window_lse = self._decode_window_lse_op(
                kv_cache,
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
            )
            prefix_out, prefix_lse = self._decode_prefix_read_op(
                source_kv_cache,
                ql_nope_flat,
                q_pe_flat,
                topk_indices,
                source_metadata.seq_lens,
                source_metadata.block_tables,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
            )
            assert window_lse is not None
            outputs, _ = merge_attn_lse_pair(
                prefix_out, prefix_lse, window_out, window_lse
            )
        else:
            prefix_out, prefix_lse = self._decode_prefix_read_op(
                source_kv_cache,
                ql_nope_flat,
                q_pe_flat,
                topk_indices,
                source_metadata.seq_lens,
                source_metadata.block_tables,
                source_metadata.query_start_loc,
                source_metadata.request_distribution,
            )
            outputs, _ = self._decode_window_lse_op(
                kv_cache,
                ql_nope_flat,
                q_pe_flat,
                kv_c_normed_flat,
                k_pe_flat,
                attn_metadata.seq_lens,
                attn_metadata.block_tables,
                attn_metadata.query_start_loc,
                attn_metadata.request_distribution,
                prior=(prefix_out, prefix_lse),
            )
        return project_out(self, outputs, input_dtype, output)


def forward_decode_standard_mla_wrapper(
    wrapper: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Run Prelude/Coda (or non-exporting Cycle-0) Decode MLA wrapper."""
    core = wrapper.mla_attn
    split_qkv_a = (
        core._split_qkv_a_proj
        if isinstance(core, DecodeDCPStandardMLAAttention)
        else None
    )
    prep = _prepare_decode_qkv_and_topk(
        wrapper, positions, hidden_states, split_qkv_a=split_qkv_a
    )
    attn_out = core(
        (prep.q_nope, prep.q_pe),
        prep.kv_c_normed,
        prep.k_pe,
        output_shape=(prep.num_tokens, wrapper.num_heads * wrapper.v_head_dim),
        topk_indices=prep.topk_indices,
        q_dcp_replicated=prep.q_dcp_replicated,
    )
    return _finalize_decode_output(wrapper, hidden_states, attn_out, prep.output_gate)


def forward_decode_cycle0_mla_wrapper(
    wrapper: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, EphemeralGkv | None]:
    """Run Cycle-0 MLA wrapper and return ``(o_proj_out, EphemeralGkv | None)``."""
    core = wrapper.mla_attn
    split_qkv_a = (
        core._split_qkv_a_proj
        if isinstance(core, DecodeDCPStandardMLAAttention)
        else None
    )
    prep = _prepare_decode_qkv_and_topk(
        wrapper, positions, hidden_states, split_qkv_a=split_qkv_a
    )
    attn_out, ephemeral_gkv = core.forward_export_gkv(
        (prep.q_nope, prep.q_pe),
        prep.kv_c_normed,
        prep.k_pe,
        topk_indices=prep.topk_indices,
        q_dcp_replicated=prep.q_dcp_replicated,
    )
    out = _finalize_decode_output(wrapper, hidden_states, attn_out, prep.output_gate)
    return out, ephemeral_gkv


def forward_decode_cycle1_mla_wrapper(
    wrapper: Any,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    prefix_gkv: EphemeralGkv | None,
) -> torch.Tensor:
    """Run Cycle-1 MLA wrapper with explicit SSA ``prefix_gkv``."""
    core = wrapper.mla_attn
    split_qkv_a = None
    if isinstance(core, DecodeDCPCycle1MLAAttention):
        source_mla = core.source_mla
        if isinstance(source_mla, DecodeDCPStandardMLAAttention):
            split_qkv_a = source_mla._split_qkv_a_proj
    prep = _prepare_decode_qkv_and_topk(
        wrapper,
        positions,
        hidden_states,
        split_qkv_a=split_qkv_a,
        hoist_kv=prefix_gkv is None,
    )
    attn_out = core(
        (prep.q_nope, prep.q_pe),
        prep.kv_c_normed,
        prep.k_pe,
        output_shape=(prep.num_tokens, wrapper.num_heads * wrapper.v_head_dim),
        topk_indices=prep.topk_indices,
        q_dcp_replicated=prep.q_dcp_replicated,
        prefix_gkv=prefix_gkv,
    )
    return _finalize_decode_output(wrapper, hidden_states, attn_out, prep.output_gate)
