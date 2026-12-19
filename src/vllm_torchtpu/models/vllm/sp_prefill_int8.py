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
"""INT8 sequence-parallel prefill for the Qwen3-VL text backbone on TPU v6e.

For token buckets >= ``TPU_SP_INT8_MIN_TOKENS`` (multiple of TP), each decoder
layer replaces two full-sequence BF16 AllReduces + replicated RMSNorm +
replicated dynamic INT8 quantization with:
  1. Local ``[M/TP, H]`` Residual Add + RMSNorm + FP32-scale per-row INT8 quant
  2. ``AllGather(int8[M/TP, H])`` + 1D squeezed ``AllGather(f32[M/TP])``
  3. ``qkv_proj`` / ``gate_up_proj`` consuming the pre-quantized ``PrequantSlot``
  4. Unchanged full-sequence QK-Norm + M-RoPE + batched_rpa attention
  5. Local ``o_proj`` / ``down_proj`` via ``quant_method.apply`` (keeping
     ``ATTN_OUT_FENCE_OP_ATTR`` and ``fused_int8_prefill_v6e`` without mutating
     ``reduce_results`` for decode buckets) followed by ``ReduceScatter(BF16)``.

Weights are not replicated: every rank keeps only its TP shard. Uses
``RowExchange.own_rows`` (device scalar ``self.rank``, never a Python int
slice) so every TP rank compiles the exact same SPMD program.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Optional, cast

import torch
from torch import nn
from vllm.model_executor.layers.attention.attention import get_attention_context

from vllm_torchtpu import envs, rope_in_graph
from vllm_torchtpu.distributed.sequence_parallel import RowExchange
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    PREQUANT_SLOT_ATTR,
    PrequantSlot,
    fused_swiglu_down_proj,
    get_fused_swiglu_down_op,
    get_prequantized_matmul_op,
    get_v6e_fused_int8_prefill_zeroslice_op,
    get_v6e_prequant_dn_q1280_ring_op,
    get_v6e_prequant_gu_q1280_ring_op,
    get_v6e_prequant_gu_q1280_ring_zs_op,
    get_v6e_prequant_int8_mlp_q1280_op,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig
    from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer
    from vllm.model_executor.models.qwen3_vl import Qwen3LLMModel
    from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)

_UPSTREAM_FORWARD = None


def maybe_patch_qwen3_vl_sp_prefill_int8(
    model_config: Optional["ModelConfig"] = None,
) -> bool | None:
    """Route the Qwen3-VL text backbone's large buckets to INT8 sequence parallel."""
    global _UPSTREAM_FORWARD
    if not envs.TPU_SP_INT8_MIN_TOKENS:
        return None
    if envs.TPU_SP_PREFILL_MIN_TOKENS:
        raise ValueError(
            "TPU_SP_INT8_MIN_TOKENS and TPU_SP_PREFILL_MIN_TOKENS are mutually "
            "exclusive."
        )
    if model_config is None:
        return False
    from vllm.model_executor.models import qwen3_vl

    from vllm_torchtpu.models.vllm.qwen3_vl_patch import _has_qwen3_vl_vision

    if not _has_qwen3_vl_vision(model_config):
        return False
    if _UPSTREAM_FORWARD is None:
        _UPSTREAM_FORWARD = qwen3_vl.Qwen3LLMModel.forward
        qwen3_vl.Qwen3LLMModel.forward = _backbone_forward
        logger.info("Applied TPU patch: Qwen3-VL INT8 sequence-parallel prefill.")
    return None


def _backbone_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: Optional["IntermediateTensors"] = None,
    inputs_embeds: torch.Tensor | None = None,
    deepstack_input_embeds: Optional["IntermediateTensors"] = None,
):
    # Must remain a module-level function (never a closure) because vLLM swaps
    # compiled bytecode into this function's __code__.
    sp = getattr(self, "sp_prefill_int8", None)
    if sp is not None and sp.serves(positions.shape[-1]):
        return sp(self, input_ids, positions, inputs_embeds, deepstack_input_embeds)
    assert _UPSTREAM_FORWARD is not None
    return _UPSTREAM_FORWARD(
        self,
        input_ids,
        positions,
        intermediate_tensors,
        inputs_embeds,
        deepstack_input_embeds,
    )


def maybe_install(model: nn.Module, token_buckets: Sequence[int]) -> None:
    """Install INT8 sequence-parallel prefill on the loaded Qwen3-VL backbone."""
    min_tokens = envs.TPU_SP_INT8_MIN_TOKENS
    if not min_tokens:
        return
    if envs.TPU_SP_PREFILL_MIN_TOKENS:
        raise ValueError(
            "TPU_SP_INT8_MIN_TOKENS and TPU_SP_PREFILL_MIN_TOKENS are mutually "
            "exclusive."
        )
    from vllm.model_executor.models.qwen3_vl import Qwen3LLMModel

    backbones = [m for m in model.modules() if isinstance(m, Qwen3LLMModel)]
    if _UPSTREAM_FORWARD is None or len(backbones) != 1:
        raise ValueError(
            "TPU_SP_INT8_MIN_TOKENS is set, but the model is not a Qwen3-VL "
            "dense text backbone."
        )
    # Build pallas.jax_op eagerly outside Dynamo before any torch.compile trace.
    get_prequantized_matmul_op()
    get_fused_swiglu_down_op()
    if envs.TPU_V6E_FUSED_INT8_MLP_V2:
        get_v6e_prequant_int8_mlp_q1280_op()
    get_v6e_fused_int8_prefill_zeroslice_op()
    if envs.TPU_V6E_SPLIT_RING_MLP:
        get_v6e_prequant_gu_q1280_ring_op()
        get_v6e_prequant_gu_q1280_ring_zs_op()
        get_v6e_prequant_dn_q1280_ring_op()
    sp = SequenceParallelInt8Prefill(backbones[0], min_tokens, token_buckets)
    backbones[0].sp_prefill_int8 = sp
    logger.info(
        "Installed INT8 sequence-parallel prefill from %d tokens (TP=%d, "
        "ring_v2=%s, %d layers armed with PrequantSlot).",
        min_tokens,
        sp.exchange.world,
        bool(envs.TPU_SP_INT8_RING_V2 and sp.exchange.world == 2),
        len(backbones[0].layers),
    )


def _all_gather_rows(x: torch.Tensor, group) -> torch.Tensor:
    """Functional all-gather along dim 0 (single wait_tensor, zero SymInt leak)."""
    out = torch.ops._c10d_functional.all_gather_into_tensor(
        x.contiguous(), group.world_size, group.device_group.group_name
    )
    return torch.ops._c10d_functional.wait_tensor(out)


def _reduce_scatter_rows(x: torch.Tensor, group) -> torch.Tensor:
    """Functional sum reduce-scatter along dim 0 (single wait_tensor)."""
    out = torch.ops._c10d_functional.reduce_scatter_tensor(
        x.contiguous(), "sum", group.world_size, group.device_group.group_name
    )
    return torch.ops._c10d_functional.wait_tensor(out)


def _all_gather_async(x: torch.Tensor, group) -> torch.Tensor:
    return torch.ops._c10d_functional.all_gather_into_tensor(
        x.contiguous(), group.world_size, group.device_group.group_name
    )


def _wait_async(x: torch.Tensor) -> torch.Tensor:
    return torch.ops._c10d_functional.wait_tensor(x)


def _quantize_per_row_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization with FP32 scales.

    Uses a reciprocal multiply in FP32 so no value wraps around in BF16.
    """
    x_f32 = x.to(torch.float32)
    abs_max = x_f32.abs().amax(dim=-1, keepdim=True)
    zero_mask = abs_max == 0.0
    scale = torch.where(zero_mask, torch.ones_like(abs_max), abs_max * (1.0 / 127.0))
    scale_inv = torch.where(zero_mask, torch.zeros_like(abs_max), 127.0 / abs_max)
    x_q = torch.clamp(torch.round(x_f32 * scale_inv), -127.0, 127.0).to(torch.int8)
    return x_q, scale


def _apply_prequant_column(
    linear: nn.Module, x_q: torch.Tensor, x_s: torch.Tensor
) -> torch.Tensor:
    """Apply a ColumnParallelLinear to pre-quantized INT8 activations."""
    weight = linear.weight
    if getattr(linear, KEEP_VLLM_LAYOUT_ATTR, False):
        weight = weight.transpose(0, 1)
    out_2d = get_prequantized_matmul_op()(
        x_q.reshape(-1, x_q.shape[-1]),
        x_s.reshape(-1, 1),
        weight,
        linear.weight_scale,
    )
    out = out_2d.reshape(*x_q.shape[:-1], out_2d.shape[-1])
    bias = (
        None
        if getattr(linear, "skip_bias_add", False)
        else getattr(linear, "bias", None)
    )
    if bias is not None:
        out = out + bias
    return out


class SequenceParallelInt8Prefill(nn.Module):
    """Zero-weight-replication INT8 sequence-parallel prefill over TP."""

    def __init__(
        self,
        backbone: "Qwen3LLMModel",
        min_tokens: int,
        token_buckets: Sequence[int],
    ) -> None:
        super().__init__()
        from vllm.distributed import get_pp_group

        from vllm_torchtpu.layers.adapter.quantization.fp8 import (
            ATTN_OUT_FENCE_OP_ATTR,
            VllmFp8LinearMethodTPU,
        )

        self._attn_out_fence_attr = ATTN_OUT_FENCE_OP_ATTR

        self.exchange = RowExchange(next(backbone.parameters()).device)
        if get_pp_group().world_size != 1 or self.exchange.world == 1:
            raise ValueError(
                "TPU_SP_INT8_MIN_TOKENS needs TP > 1 and no pipeline parallelism."
            )
        if getattr(backbone, "aux_hidden_state_layers", ()):
            raise ValueError(
                "TPU_SP_INT8_MIN_TOKENS does not return auxiliary hidden states."
            )
        self.min_tokens = min_tokens
        if odd := [n for n in token_buckets if n >= min_tokens and not self.serves(n)]:
            raise ValueError(
                f"TPU_SP_INT8_MIN_TOKENS={min_tokens} needs every token bucket "
                f"at or above it to be a multiple of TP={self.exchange.world}, "
                f"got {odd}."
            )

        for layer_idx, layer in enumerate(
            cast("Sequence[Qwen3DecoderLayer]", backbone.layers)
        ):
            attn, mlp = layer.self_attn, layer.mlp
            for name, proj in (
                ("qkv_proj", attn.qkv_proj),
                ("gate_up_proj", mlp.gate_up_proj),
            ):
                if not isinstance(proj.quant_method, VllmFp8LinearMethodTPU):
                    raise ValueError(
                        f"Layer {layer_idx} {name} must use VllmFp8LinearMethodTPU "
                        f"for TPU_SP_INT8_MIN_TOKENS, got {type(proj.quant_method)}"
                    )
                if proj.weight.dtype != torch.int8:
                    raise ValueError(
                        f"Layer {layer_idx} {name} weight dtype must be int8, "
                        f"got {proj.weight.dtype}"
                    )
                setattr(proj, PREQUANT_SLOT_ATTR, PrequantSlot())
            for name, proj in (
                ("o_proj", attn.o_proj),
                ("down_proj", mlp.down_proj),
            ):
                if getattr(proj, "bias", None) is not None:
                    raise ValueError(
                        f"Layer {layer_idx} {name} has bias; TPU_SP_INT8_MIN_TOKENS "
                        "requires bias=None on row-parallel projections."
                    )

        # Eagerly build the fused QKV + QK-Norm + NeoX M-RoPE ops and the
        # QKV-split + QK-Norm + NeoX M-RoPE op before torch.compile.
        self._qk_norm_rope_op = None
        self._fused_qkv_qk_norm_rope_ops = None
        self._fused_qkv_qk_norm_rope_hm_ops = None
        self._fused_qkv_qk_norm_rope_fp8kv_ops = None
        self._qk_norm_rope_spec = None
        layers_seq = cast("Sequence[Qwen3DecoderLayer]", backbone.layers)
        if (
            envs.TPU_V6E_FUSED_QK_NORM_ROPE
            or envs.TPU_V6E_FUSED_QKV_QK_NORM_ROPE
            or envs.TPU_V6E_FUSED_QKV_HEAD_MAJOR
        ) and layers_seq:
            a0 = layers_seq[0].self_attn
            rot0 = getattr(a0, "rotary_emb", None)
            spec0 = getattr(rot0, "_in_graph_spec", None)
            q_norm0 = getattr(a0, "q_norm", None)
            k_norm0 = getattr(a0, "k_norm", None)
            if (
                spec0 is not None
                and spec0.is_neox_style
                and spec0.rotary_dim == a0.head_dim == 128
                and q_norm0 is not None
                and k_norm0 is not None
                and q_norm0.variance_epsilon == k_norm0.variance_epsilon
            ):
                eps0 = float(q_norm0.variance_epsilon)
                q_dim0 = int(a0.q_size)
                kv_dim0 = int(a0.kv_size)
                hidden_qkv0 = int(layers_seq[0].input_layernorm.weight.shape[0])
                uniform_qk = all(
                    int(lyr.self_attn.q_size) == q_dim0
                    and int(lyr.self_attn.kv_size) == kv_dim0
                    and int(lyr.self_attn.head_dim) == 128
                    and getattr(lyr.self_attn, "q_norm", None) is not None
                    and getattr(lyr.self_attn, "k_norm", None) is not None
                    and float(lyr.self_attn.q_norm.variance_epsilon) == eps0
                    and float(lyr.self_attn.k_norm.variance_epsilon) == eps0
                    and getattr(lyr.self_attn.rotary_emb, "_in_graph_spec", None)
                    is not None
                    and lyr.self_attn.rotary_emb._in_graph_spec.is_neox_style
                    and lyr.self_attn.rotary_emb._in_graph_spec.rotary_dim == 128
                    for lyr in layers_seq
                )
                if uniform_qk:
                    from vllm_torchtpu.kernels.v6e_qk_norm_neox_rope import (
                        get_v6e_fused_qkv_qk_norm_neox_rope_fp8kv_ops,
                        get_v6e_fused_qkv_qk_norm_neox_rope_headmajor_ops,
                        get_v6e_fused_qkv_qk_norm_neox_rope_zs_ops,
                        get_v6e_qk_norm_neox_rope_op,
                    )

                    if envs.TPU_V6E_FUSED_QK_NORM_ROPE:
                        self._qk_norm_rope_op = get_v6e_qk_norm_neox_rope_op(
                            q_dim0, kv_dim0, 128, eps0
                        )
                    if (
                        (
                            envs.TPU_V6E_FUSED_QKV_QK_NORM_ROPE
                            or envs.TPU_V6E_FUSED_QKV_HEAD_MAJOR
                        )
                        and self.exchange.world == 2
                        and hidden_qkv0 % 128 == 0
                        and all(
                            not getattr(
                                lyr.self_attn.qkv_proj, KEEP_VLLM_LAYOUT_ATTR, False
                            )
                            and getattr(lyr.self_attn.qkv_proj, "weight", None)
                            is not None
                            and lyr.self_attn.qkv_proj.weight.dtype == torch.int8
                            and tuple(lyr.self_attn.qkv_proj.weight.shape)
                            == (hidden_qkv0, q_dim0 + 2 * kv_dim0)
                            and getattr(lyr.self_attn.qkv_proj, "weight_scale", None)
                            is not None
                            and int(lyr.self_attn.qkv_proj.weight_scale.numel())
                            == q_dim0 + 2 * kv_dim0
                            and getattr(lyr.self_attn.qkv_proj, "bias", None) is None
                            and getattr(lyr.self_attn.qkv_proj, "input_scale", None)
                            is None
                            for lyr in layers_seq
                        )
                    ):
                        if envs.TPU_V6E_FUSED_QKV_QK_NORM_ROPE:
                            self._fused_qkv_qk_norm_rope_ops = (
                                get_v6e_fused_qkv_qk_norm_neox_rope_zs_ops(
                                    hidden_qkv0, q_dim0, kv_dim0, 128, eps0
                                )
                            )
                        num_kv_heads0 = kv_dim0 // 128
                        heads_per_kv0 = (q_dim0 // 128) // num_kv_heads0
                        if (
                            envs.TPU_V6E_HEADMAJOR_MIXED_PREFILL
                            and envs.TPU_V6E_FUSED_QKV_HEAD_MAJOR
                            and q_dim0 == 4096
                            and kv_dim0 == 512
                            and num_kv_heads0 % 2 == 0
                            and heads_per_kv0 % 2 == 0
                        ):
                            self._fused_qkv_qk_norm_rope_hm_ops = (
                                get_v6e_fused_qkv_qk_norm_neox_rope_headmajor_ops(
                                    hidden_qkv0, q_dim0, kv_dim0, 128, eps0
                                )
                            )
                        import os as _os_sp_fp8kv
                        if (
                            _os_sp_fp8kv.environ.get("TPU_V6E_QKV_FP8KV", "0") == "1"
                            and q_dim0 == 4096
                            and kv_dim0 == 512
                        ):
                            self._fused_qkv_qk_norm_rope_fp8kv_ops = (
                                get_v6e_fused_qkv_qk_norm_neox_rope_fp8kv_ops(
                                    hidden_qkv0, q_dim0, kv_dim0, 128, eps0
                                )
                            )
                    self._qk_norm_rope_spec = spec0
                    logger.info(
                        "Armed TPU v6e fused QK-Norm + MXU NeoX M-RoPE "
                        "(q_dim=%d, kv_dim=%d, head_dim=128, eps=%g, "
                        "fused_qkv=%s, head_major=%s).",
                        q_dim0,
                        kv_dim0,
                        eps0,
                        self._fused_qkv_qk_norm_rope_ops is not None,
                        self._fused_qkv_qk_norm_rope_hm_ops is not None,
                    )

        # Eagerly build fused residual add + RMSNorm + per-row INT8 quant ops
        # (2-input and 3-input variants).
        self._fused_norm_quant_op = None
        self._fused_add3_norm_quant_op = None
        self._fused_add3_zs_norm_quant_op = None
        if (
            envs.TPU_V6E_FUSED_NORM_QUANT or envs.TPU_V6E_FUSED_ADD3_NORM_QUANT
        ) and layers_seq:
            ln0 = layers_seq[0].input_layernorm
            hidden0 = int(ln0.weight.shape[0])
            neps0 = float(ln0.variance_epsilon)
            uniform_ln = hidden0 % 128 == 0 and all(
                int(lyr.input_layernorm.weight.shape[0]) == hidden0
                and float(lyr.input_layernorm.variance_epsilon) == neps0
                and int(lyr.post_attention_layernorm.weight.shape[0]) == hidden0
                and float(lyr.post_attention_layernorm.variance_epsilon) == neps0
                for lyr in layers_seq
            )
            if uniform_ln:
                from vllm_torchtpu.kernels.v6e_fused_add_rmsnorm_quant import (
                    get_v6e_fused_add3_rmsnorm_quant_op,
                    get_v6e_fused_add3_zeroslice_rmsnorm_quant_op,
                    get_v6e_fused_add_rmsnorm_quant_op,
                )

                if envs.TPU_V6E_FUSED_NORM_QUANT:
                    self._fused_norm_quant_op = get_v6e_fused_add_rmsnorm_quant_op(
                        hidden0, neps0
                    )
                if envs.TPU_V6E_FUSED_ADD3_NORM_QUANT:
                    self._fused_add3_norm_quant_op = (
                        get_v6e_fused_add3_rmsnorm_quant_op(hidden0, neps0)
                    )
                    if self.exchange.world == 2:
                        self._fused_add3_zs_norm_quant_op = (
                            get_v6e_fused_add3_zeroslice_rmsnorm_quant_op(
                                hidden0, neps0
                            )
                        )
                logger.info(
                    "Armed TPU v6e fused Add + RMSNorm + INT8-Quant prefill kernel "
                    "(hidden_dim=%d, eps=%g, add3=%s, add3_zs=%s).",
                    hidden0,
                    neps0,
                    self._fused_add3_norm_quant_op is not None,
                    self._fused_add3_zs_norm_quant_op is not None,
                )

        # Eagerly build the zero-slice o_proj op (TP=2): it reads the full
        # attention output and selects the peer/own row half inside the kernel.
        self._oproj_zs_op = None
        if (
            self.exchange.world == 2
            and layers_seq
            and all(
                not getattr(lyr.self_attn.o_proj, KEEP_VLLM_LAYOUT_ATTR, False)
                and getattr(lyr.self_attn.o_proj, "weight", None) is not None
                and lyr.self_attn.o_proj.weight.dtype == torch.int8
                and getattr(lyr.self_attn.o_proj, "weight_scale", None) is not None
                and lyr.self_attn.o_proj.weight_scale.ndim == 1
                and getattr(lyr.self_attn.o_proj, "bias", None) is None
                and getattr(lyr.self_attn.o_proj, "input_scale", None) is None
                for lyr in layers_seq
            )
        ):
            self._oproj_zs_op = get_v6e_fused_int8_prefill_zeroslice_op()
            logger.info("Armed TPU v6e zero-slice o_proj prefill kernel.")

    def serves(self, num_tokens: int) -> bool:
        return num_tokens >= self.min_tokens and num_tokens % self.exchange.world == 0

    def forward(
        self,
        backbone: "Qwen3LLMModel",
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        deepstack_input_embeds: Optional["IntermediateTensors"],
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = backbone.embed_input_ids(input_ids)
        exchange = self.exchange
        full_tokens = int(positions.shape[-1])
        # Compare with `<` (not `==` half) so Dynamo mark_dynamic does not raise
        # ConstraintViolationError; inputs may already be this rank's half.
        if int(inputs_embeds.shape[0]) < full_tokens:
            hidden_states, residual = inputs_embeds, None
        else:
            hidden_states, residual = exchange.own_rows(inputs_embeds), None
        layers = cast("Sequence[Qwen3DecoderLayer]", backbone.layers)
        rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None
        if (
            (
                self._fused_qkv_qk_norm_rope_ops is not None
                or self._fused_qkv_qk_norm_rope_hm_ops is not None
                or self._fused_qkv_qk_norm_rope_fp8kv_ops is not None
                or self._qk_norm_rope_op is not None
            )
            and self._qk_norm_rope_spec is not None
            and full_tokens % 128 == 0
        ):
            spec = self._qk_norm_rope_spec
            pos_for_freq, _ = rope_in_graph._prepare_in_graph_positions(
                positions, spec.dim_modalities, is_mrope=spec.is_mrope
            )
            target_dtype = (
                hidden_states.dtype if spec.match_query_dtype else spec.cache_dtype
            )
            cos_sin = rope_in_graph.eval_spec_cos_sin(spec, pos_for_freq, target_dtype)
            cos_half, sin_half = cos_sin.chunk(2, dim=-1)
            rope_tables = (
                torch.cat((cos_half, cos_half), dim=-1).contiguous(),
                torch.cat((sin_half, sin_half), dim=-1).contiguous(),
            )
        use_add3 = (
            self._fused_add3_norm_quant_op is not None
            and hidden_states.shape[0] % 128 == 0
            and envs.TPU_SP_INT8_RING_V2
            and exchange.world == 2
        )
        hidden_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        num_layers = len(layers)
        for layer_idx, layer in enumerate(layers):
            has_ds = deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            )
            is_last = layer_idx == num_layers - 1
            defer_mlp_add = use_add3 and not is_last and not has_ds
            out, residual = self._layer(
                layer,
                positions,
                hidden_states,
                residual,
                rope_tables,
                hidden_pair=hidden_pair,
                defer_mlp_add=defer_mlp_add,
            )
            if isinstance(out, tuple):
                hidden_pair = out
                hidden_states = None
            else:
                hidden_pair = None
                hidden_states = out
                if has_ds:
                    assert deepstack_input_embeds is not None
                    ds_raw = deepstack_input_embeds.tensors[
                        f"deepstack_input_embeds_{layer_idx}"
                    ]
                    ds = (
                        ds_raw
                        if int(ds_raw.shape[0]) < full_tokens
                        else exchange.own_rows(ds_raw)
                    )
                    if use_add3 and not is_last:
                        hidden_pair = (hidden_states, ds)
                        hidden_states = None
                    else:
                        hidden_states = hidden_states + ds
        assert hidden_states is not None
        hidden_states, _ = backbone.norm(hidden_states, residual)
        return _all_gather_rows(hidden_states, exchange.group)

    def _apply_swiglu_down(self, mlp: nn.Module, gu: torch.Tensor) -> torch.Tensor:
        dn = mlp.down_proj
        if (
            envs.TPU_V6E_FUSED_SWIGLU_DOWN
            and dn.weight.dtype == torch.int8
            and tuple(dn.weight.shape) in ((6400, 5120), (12800, 5120))
            and not getattr(dn, KEEP_VLLM_LAYOUT_ATTR, False)
        ):
            return fused_swiglu_down_proj(
                gu,
                dn.weight,
                dn.weight_scale,
                w8a16_max_rows=getattr(dn.quant_method, "w8a16_max_rows", 0),
            )
        mlp_act = mlp.act_fn(gu)
        return dn.quant_method.apply(dn, mlp_act)

    def _qkv_ring_v2_tp2(
        self,
        attn: nn.Module,
        h_sp: torch.Tensor | None,
        prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """TP=2 pure-funcol overlapped INT8 AG + qkv_proj (peer-replay safe)."""
        group = self.exchange.group
        peer_idx = self.exchange.others_index

        if prequant is not None:
            h_q_own, h_s_own = prequant
        else:
            assert h_sp is not None
            h_q_own, h_s_own = _quantize_per_row_int8(h_sp)
        ag_q = _all_gather_async(h_q_own, group)
        ag_s = _all_gather_async(h_s_own.squeeze(-1), group)
        # Overlap the input INT8 all-gather with the own [M/2] qkv_proj GEMM.
        qkv_own = _apply_prequant_column(attn.qkv_proj, h_q_own, h_s_own)
        h_q_peer = _wait_async(ag_q).unflatten(0, (2, -1)).index_select(0, peer_idx)[0]
        h_s_peer = (
            _wait_async(ag_s)
            .unflatten(0, (2, -1))
            .index_select(0, peer_idx)[0]
            .unsqueeze(-1)
        )
        qkv_peer = _apply_prequant_column(attn.qkv_proj, h_q_peer, h_s_peer)
        return self.exchange.in_rank_order(qkv_own, qkv_peer[None]).flatten(0, 1)

    def _qkv_qknorm_rope_fused_tp2(
        self,
        attn: nn.Module,
        h_q_own: torch.Tensor,
        h_s_own: torch.Tensor,
        rope_tables: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TP=2 overlapped INT8 AG + fused QKV + QK-Norm + NeoX M-RoPE.

        The own half is computed while the all-gather runs; the in-place op then
        reads the full gathered activations and selects the peer rows itself.
        """
        assert self._fused_qkv_qk_norm_rope_ops is not None
        alloc_op, inplace_zs_op = self._fused_qkv_qk_norm_rope_ops
        group = self.exchange.group
        w_qkv = cast(torch.Tensor, attn.qkv_proj.weight)
        sw_qkv = cast(torch.Tensor, attn.qkv_proj.weight_scale)
        wq = attn.q_norm.weight
        wk = attn.k_norm.weight
        cos_full, sin_full = rope_tables
        rank = self.exchange.rank

        ag_q = _all_gather_async(h_q_own, group)
        ag_s = _all_gather_async(h_s_own.squeeze(-1), group)
        q_buf, k_buf, v_buf = alloc_op(
            h_q_own, h_s_own, w_qkv, sw_qkv, wq, wk, cos_full, sin_full, rank
        )
        return inplace_zs_op(
            _wait_async(ag_q),
            _wait_async(ag_s),
            w_qkv,
            sw_qkv,
            wq,
            wk,
            cos_full,
            sin_full,
            rank,
            q_buf,
            k_buf,
            v_buf,
        )

    def _qkv_qknorm_rope_fused_fp8kv_tp2(
        self,
        attn: nn.Module,
        h_q_own: torch.Tensor,
        h_s_own: torch.Tensor,
        rope_tables: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """TP=2 overlapped INT8 AG + fused QKV + QK-Norm + NeoX M-RoPE + FP8 KV pack."""
        assert self._fused_qkv_qk_norm_rope_fp8kv_ops is not None
        alloc_op, inplace_zs_op = self._fused_qkv_qk_norm_rope_fp8kv_ops
        group = self.exchange.group
        w_qkv = cast(torch.Tensor, attn.qkv_proj.weight)
        sw_qkv = cast(torch.Tensor, attn.qkv_proj.weight_scale)
        wq = attn.q_norm.weight
        wk = attn.k_norm.weight
        cos_full, sin_full = rope_tables
        rank = self.exchange.rank
        ag_q = _all_gather_async(h_q_own, group)
        ag_s = _all_gather_async(h_s_own.squeeze(-1), group)
        q_buf, kv_buf = alloc_op(
            h_q_own, h_s_own, w_qkv, sw_qkv, wq, wk, cos_full, sin_full, rank
        )
        return inplace_zs_op(
            _wait_async(ag_q),
            _wait_async(ag_s),
            w_qkv,
            sw_qkv,
            wq,
            wk,
            cos_full,
            sin_full,
            rank,
            q_buf,
            kv_buf,
        )

    def _qkv_qknorm_rope_fused_hm_tp2(
        self,
        attn: nn.Module,
        h_q_own: torch.Tensor,
        h_s_own: torch.Tensor,
        rope_tables: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """TP=2 overlapped INT8 AG + head-major QKV+QK-Norm+P256 NeoX M-RoPE."""
        assert self._fused_qkv_qk_norm_rope_hm_ops is not None
        alloc_op, inplace_zs_op = self._fused_qkv_qk_norm_rope_hm_ops
        group = self.exchange.group
        w_qkv = cast(torch.Tensor, attn.qkv_proj.weight)
        sw_qkv = cast(torch.Tensor, attn.qkv_proj.weight_scale)
        wq = attn.q_norm.weight
        wk = attn.k_norm.weight
        cos_full, sin_full = rope_tables
        rank = self.exchange.rank

        ag_q = _all_gather_async(h_q_own, group)
        ag_s = _all_gather_async(h_s_own.squeeze(-1), group)
        q_buf, k_buf, v_buf = alloc_op(
            h_q_own, h_s_own, w_qkv, sw_qkv, wq, wk, cos_full, sin_full, rank
        )
        return inplace_zs_op(
            _wait_async(ag_q),
            _wait_async(ag_s),
            w_qkv,
            sw_qkv,
            wq,
            wk,
            cos_full,
            sin_full,
            rank,
            q_buf,
            k_buf,
            v_buf,
        )

    def _o_proj_ring_v2_tp2(
        self,
        attn: nn.Module,
        attn_out: torch.Tensor,
        return_pair: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """TP=2 overlapped o_proj + partial exchange (peer-replay safe).

        With ``return_pair`` returns ``(own_partial, all_gathered_partials)``
        for the fused Add3 zero-slice norm-quant kernel.
        """
        group = self.exchange.group
        peer_idx = self.exchange.others_index
        m_half = attn_out.shape[0] // 2
        w8a16_max_rows = getattr(attn.o_proj.quant_method, "w8a16_max_rows", 0)
        use_oproj_zs = (
            self._oproj_zs_op is not None
            and envs.TPU_V6E_FUSED_INT8_PREFILL
            and m_half >= 384
            and m_half % 128 == 0
            and m_half > w8a16_max_rows
        )
        if use_oproj_zs:
            assert self._oproj_zs_op is not None
            fence = getattr(attn.o_proj, self._attn_out_fence_attr, None)
            x_full = fence(attn_out) if fence is not None else attn_out
            w_o = cast(torch.Tensor, attn.o_proj.weight)
            sw_o = cast(torch.Tensor, attn.o_proj.weight_scale)
            x_full_2d = x_full.reshape(-1, w_o.shape[0])
            o_for_peer = self._oproj_zs_op(x_full_2d, w_o, sw_o, peer_idx)
            ex_o = _all_gather_async(o_for_peer, group)
            o_for_own = self._oproj_zs_op(x_full_2d, w_o, sw_o, self.exchange.rank)
        else:
            attn_2 = attn_out.unflatten(0, (2, -1))
            attn_own = attn_2.index_select(0, self.exchange.rank)[0]
            attn_peer = attn_2.index_select(0, peer_idx)[0]
            # Peer rows first, then overlap the async exchange with the own rows.
            o_for_peer = attn.o_proj.quant_method.apply(attn.o_proj, attn_peer)
            ex_o = _all_gather_async(o_for_peer, group)
            o_for_own = attn.o_proj.quant_method.apply(attn.o_proj, attn_own)
        ex_o_full = _wait_async(ex_o)
        if return_pair:
            return o_for_own, ex_o_full
        o_recv = ex_o_full.unflatten(0, (2, -1)).index_select(0, peer_idx)[0]
        return o_for_own + o_recv

    def _use_fused_int8_mlp_tp2(self, mlp: nn.Module) -> bool:
        gu, dn = mlp.gate_up_proj, mlp.down_proj
        return bool(
            (envs.TPU_V6E_FUSED_INT8_MLP_V2 or envs.TPU_V6E_SPLIT_RING_MLP)
            and gu.weight.dtype == torch.int8
            and dn.weight.dtype == torch.int8
            and tuple(gu.weight.shape) == (5120, 25600)
            and tuple(dn.weight.shape) == (12800, 5120)
            and not getattr(gu, KEEP_VLLM_LAYOUT_ATTR, False)
            and not getattr(dn, KEEP_VLLM_LAYOUT_ATTR, False)
            and getattr(gu, "bias", None) is None
        )

    def _apply_mlp_prequant(
        self, mlp: nn.Module, h_q: torch.Tensor, h_s: torch.Tensor
    ) -> torch.Tensor:
        gu, dn = mlp.gate_up_proj, mlp.down_proj
        if self._use_fused_int8_mlp_tp2(mlp):
            out_2d = get_v6e_prequant_int8_mlp_q1280_op()(
                h_q.reshape(-1, h_q.shape[-1]),
                h_s.reshape(-1, 1),
                gu.weight,
                gu.weight_scale,
                dn.weight,
                dn.weight_scale,
            )
            return out_2d.reshape(*h_q.shape[:-1], dn.weight.shape[-1])
        gu_out = _apply_prequant_column(gu, h_q, h_s)
        return self._apply_swiglu_down(mlp, gu_out)

    def _mlp_ring_v2_tp2(
        self,
        mlp: nn.Module,
        h2_sp: torch.Tensor | None,
        prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_add: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """TP=2 MLP with the INT8 all-gather and partial exchange overlapped.

        With ``defer_add`` (single-exchange paths only) returns
        ``(own_partial, all_gathered_partials)`` so the next layer's fused Add3
        zero-slice norm-quant kernel performs the residual add.
        """
        group = self.exchange.group
        peer_idx = self.exchange.others_index

        if prequant is not None:
            h_q_own, h_s_own = prequant
        else:
            assert h2_sp is not None
            h_q_own, h_s_own = _quantize_per_row_int8(h2_sp)
        ag_q = _all_gather_async(h_q_own, group)
        ag_s = _all_gather_async(h_s_own.squeeze(-1), group)

        def _recv_peer() -> tuple[torch.Tensor, torch.Tensor]:
            return (
                _wait_async(ag_q).unflatten(0, (2, -1)).index_select(0, peer_idx)[0],
                _wait_async(ag_s)
                .unflatten(0, (2, -1))
                .index_select(0, peer_idx)[0]
                .unsqueeze(-1),
            )

        m_sp = h_q_own.shape[0]
        if (
            envs.TPU_V6E_SPLIT_RING_MLP
            and self._use_fused_int8_mlp_tp2(mlp)
            and m_sp >= 768 and m_sp % 128 == 0
        ):
            # Split gate_up / down ring: each weight is read twice per layer with
            # a single compiled shape (M=5760), 4 Pallas calls per layer:
            #   1. gu_own hides ag_q / ag_s
            #   2. gu_peer (reads the full all-gather) -> dn_peer -> launch ex_p
            #   3. dn_own hides ex_p -> dn_own + recv
            gu, dn = mlp.gate_up_proj, mlp.down_proj
            gu_op = get_v6e_prequant_gu_q1280_ring_op()
            dn_op = get_v6e_prequant_dn_q1280_ring_op()
            act_q_own, act_s_own = gu_op(
                h_q_own.reshape(-1, h_q_own.shape[-1]),
                h_s_own.reshape(-1, 1),
                gu.weight,
                gu.weight_scale,
            )
            act_q_peer, act_s_peer = get_v6e_prequant_gu_q1280_ring_zs_op()(
                _wait_async(ag_q),
                _wait_async(ag_s),
                gu.weight,
                gu.weight_scale,
                peer_idx,
            )
            dn_peer = dn_op(act_q_peer, act_s_peer, dn.weight, dn.weight_scale).reshape(
                *h_q_own.shape[:-1], dn.weight.shape[-1]
            )
            ex_p = _all_gather_async(dn_peer, group)
            dn_own = dn_op(act_q_own, act_s_own, dn.weight, dn.weight_scale).reshape(
                *h_q_own.shape[:-1], dn.weight.shape[-1]
            )
            ex_p_full = _wait_async(ex_p)
            if defer_add:
                return dn_own, ex_p_full
            recv = ex_p_full.unflatten(0, (2, -1)).index_select(0, peer_idx)[0]
            return dn_own + recv
        # Prefer 256/128-lane aligned halves (e.g., 5760 -> 2816 + 2944) so
        # both chunks avoid MXU/Pallas sub-tile padding.
        cand_half = ((m_sp // 2) // 256) * 256
        if cand_half == 0:
            cand_half = ((m_sp // 2) // 128) * 128
        if cand_half > 0 and (m_sp - cand_half) > 0 and (m_sp - cand_half) % 128 == 0:
            half = cand_half
        else:
            half = m_sp // 2 if m_sp % 2 == 0 else 0
        if half > 0 and (m_sp - half) > 0:
            # 1. Own first half [M/4] hides the input INT8 all-gather.
            dn_own_0 = self._apply_mlp_prequant(mlp, h_q_own[:half], h_s_own[:half])

            h_q_peer, h_s_peer = _recv_peer()

            # 2. Peer first half [M/4] -> launch ex_p0.
            dn_p0 = self._apply_mlp_prequant(mlp, h_q_peer[:half], h_s_peer[:half])
            ex_p0 = _all_gather_async(dn_p0, group)

            # 3. Peer second half [M/4] hides ex_p0 -> launch ex_p1.
            dn_p1 = self._apply_mlp_prequant(mlp, h_q_peer[half:], h_s_peer[half:])
            ex_p1 = _all_gather_async(dn_p1, group)

            # 4. Own second half [M/4] hides ex_p1.
            dn_own_1 = self._apply_mlp_prequant(mlp, h_q_own[half:], h_s_own[half:])

            recv_0 = (
                _wait_async(ex_p0).unflatten(0, (2, -1)).index_select(0, peer_idx)[0]
            )
            recv_1 = (
                _wait_async(ex_p1).unflatten(0, (2, -1)).index_select(0, peer_idx)[0]
            )
            return torch.cat([dn_own_0 + recv_0, dn_own_1 + recv_1], dim=0)

        dn_own = self._apply_mlp_prequant(mlp, h_q_own, h_s_own)
        h_q_peer, h_s_peer = _recv_peer()
        dn_p = self._apply_mlp_prequant(mlp, h_q_peer, h_s_peer)
        ex_p = _all_gather_async(dn_p, group)
        ex_p_full = _wait_async(ex_p)
        if defer_add:
            return dn_own, ex_p_full
        recv = ex_p_full.unflatten(0, (2, -1)).index_select(0, peer_idx)[0]
        return dn_own + recv

    def _layer(
        self,
        layer: "Qwen3DecoderLayer",
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor | None,
        rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None,
        hidden_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_mlp_add: bool = False,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        attn, mlp = layer.self_attn, layer.mlp
        group = self.exchange.group
        use_ring_v2_tp2 = envs.TPU_SP_INT8_RING_V2 and self.exchange.world == 2
        m_sp = (
            hidden_pair[0].shape[0]
            if hidden_pair is not None
            else cast(torch.Tensor, hidden_states).shape[0]
        )
        use_fused_nq = self._fused_norm_quant_op is not None and m_sp % 128 == 0
        use_add3_nq = self._fused_add3_norm_quant_op is not None and m_sp % 128 == 0
        use_fused_qkv_rope = (
            use_ring_v2_tp2
            and rope_tables is not None
            and self._fused_qkv_qk_norm_rope_ops is not None
            and m_sp % 128 == 0
        )
        use_head_major = (
            use_ring_v2_tp2
            and rope_tables is not None
            and self._fused_qkv_qk_norm_rope_hm_ops is not None
            and m_sp % 128 == 0
            and m_sp * 2 >= 11520
            and getattr(attn.attn.impl, "rpa_kernel_hm", None) is not None
        )
        use_fp8kv = (
            (not use_head_major)
            and use_ring_v2_tp2
            and rope_tables is not None
            and self._fused_qkv_qk_norm_rope_fp8kv_ops is not None
            and m_sp % 128 == 0
            and getattr(attn.attn.impl, "rpa_kernel_fp8kv", None) is not None
        )
        kv_fp8: torch.Tensor | None = None

        # 1. Local [M/TP, H] residual + input RMSNorm + INT8 quant, then
        #    AG(int8, 1D f32 scale) + qkv_proj.
        qkv: torch.Tensor | None = None
        q: torch.Tensor | None = None
        k: torch.Tensor | None = None
        v: torch.Tensor | None = None
        if hidden_pair is not None:
            assert residual is not None and self._fused_add3_norm_quant_op is not None
            a_in, b_in = hidden_pair[0], hidden_pair[1]
            if (
                self._fused_add3_zs_norm_quant_op is not None
                and b_in.shape[0] == 2 * a_in.shape[0]
            ):
                residual, h_q_sp, h_s_sp = self._fused_add3_zs_norm_quant_op(
                    a_in,
                    b_in,
                    residual,
                    layer.input_layernorm.weight,
                    self.exchange.others_index,
                )
            else:
                residual, h_q_sp, h_s_sp = self._fused_add3_norm_quant_op(
                    a_in, b_in, residual, layer.input_layernorm.weight
                )
            if use_head_major:
                assert rope_tables is not None
                q, k, v = self._qkv_qknorm_rope_fused_hm_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fp8kv:
                assert rope_tables is not None
                q, kv_fp8 = self._qkv_qknorm_rope_fused_fp8kv_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fused_qkv_rope:
                assert rope_tables is not None
                q, k, v = self._qkv_qknorm_rope_fused_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_ring_v2_tp2:
                qkv = self._qkv_ring_v2_tp2(attn, None, prequant=(h_q_sp, h_s_sp))
            else:
                h_q = _all_gather_rows(h_q_sp, group)
                h_s = _all_gather_rows(h_s_sp.squeeze(-1), group).unsqueeze(-1)
                qkv = _apply_prequant_column(attn.qkv_proj, h_q, h_s)
        elif residual is None:
            assert hidden_states is not None
            residual = hidden_states
            h_sp = layer.input_layernorm(hidden_states)
            if use_head_major:
                assert rope_tables is not None
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                q, k, v = self._qkv_qknorm_rope_fused_hm_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fp8kv:
                assert rope_tables is not None
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                q, kv_fp8 = self._qkv_qknorm_rope_fused_fp8kv_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fused_qkv_rope:
                assert rope_tables is not None
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                q, k, v = self._qkv_qknorm_rope_fused_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_ring_v2_tp2:
                qkv = self._qkv_ring_v2_tp2(attn, h_sp)
            else:
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                h_q = _all_gather_rows(h_q_sp, group)
                h_s = _all_gather_rows(h_s_sp.squeeze(-1), group).unsqueeze(-1)
                qkv = _apply_prequant_column(attn.qkv_proj, h_q, h_s)
        elif use_fused_nq:
            assert hidden_states is not None and self._fused_norm_quant_op is not None
            residual, h_q_sp, h_s_sp = self._fused_norm_quant_op(
                hidden_states, residual, layer.input_layernorm.weight
            )
            if use_head_major:
                assert rope_tables is not None
                q, k, v = self._qkv_qknorm_rope_fused_hm_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fp8kv:
                assert rope_tables is not None
                q, kv_fp8 = self._qkv_qknorm_rope_fused_fp8kv_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fused_qkv_rope:
                assert rope_tables is not None
                q, k, v = self._qkv_qknorm_rope_fused_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_ring_v2_tp2:
                qkv = self._qkv_ring_v2_tp2(attn, None, prequant=(h_q_sp, h_s_sp))
            else:
                h_q = _all_gather_rows(h_q_sp, group)
                h_s = _all_gather_rows(h_s_sp.squeeze(-1), group).unsqueeze(-1)
                qkv = _apply_prequant_column(attn.qkv_proj, h_q, h_s)
        else:
            assert hidden_states is not None
            h_sp, residual = layer.input_layernorm(hidden_states, residual)
            if use_head_major:
                assert rope_tables is not None
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                q, k, v = self._qkv_qknorm_rope_fused_hm_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fp8kv:
                assert rope_tables is not None
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                q, kv_fp8 = self._qkv_qknorm_rope_fused_fp8kv_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_fused_qkv_rope:
                assert rope_tables is not None
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                q, k, v = self._qkv_qknorm_rope_fused_tp2(
                    attn, h_q_sp, h_s_sp, rope_tables
                )
            elif use_ring_v2_tp2:
                qkv = self._qkv_ring_v2_tp2(attn, h_sp)
            else:
                h_q_sp, h_s_sp = _quantize_per_row_int8(h_sp)
                h_q = _all_gather_rows(h_q_sp, group)
                h_s = _all_gather_rows(h_s_sp.squeeze(-1), group).unsqueeze(-1)
                qkv = _apply_prequant_column(attn.qkv_proj, h_q, h_s)

        # 2. Full-sequence QK-Norm + M-RoPE + batched_rpa attention
        if use_head_major:
            attn_metadata, _, kv_cache, _ = get_attention_context(attn.attn.layer_name)
            attn_out = attn.attn.impl.forward_headmajor(
                attn.attn, q, k, v, kv_cache, attn_metadata
            )
        elif use_fp8kv:
            assert q is not None and kv_fp8 is not None
            attn_metadata, _, kv_cache, _ = get_attention_context(attn.attn.layer_name)
            attn_out = attn.attn.impl.forward_fp8kv(
                attn.attn, q, kv_fp8, kv_cache, attn_metadata
            )
        else:
            if use_fused_qkv_rope:
                pass
            elif rope_tables is not None and self._qk_norm_rope_op is not None:
                assert qkv is not None
                cos_full, sin_full = rope_tables
                q, k, v = self._qk_norm_rope_op(
                    qkv, attn.q_norm.weight, attn.k_norm.weight, cos_full, sin_full
                )
            else:
                assert qkv is not None
                q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
                q_by_head = q.view(
                    *q.shape[:-1], q.shape[-1] // attn.head_dim, attn.head_dim
                )
                q = attn.q_norm(q_by_head).view(q.shape)
                k_by_head = k.view(
                    *k.shape[:-1], k.shape[-1] // attn.head_dim, attn.head_dim
                )
                k = attn.k_norm(k_by_head).view(k.shape)
                q, k = attn.rotary_emb(positions, q, k)
            attn_out = attn.attn(q, k, v)

        # 3. Local o_proj (keeps ATTN_OUT_FENCE_OP_ATTR and the fused INT8
        #    prefill kernel) + reduce-scatter(BF16).
        if use_ring_v2_tp2:
            o_sp = self._o_proj_ring_v2_tp2(attn, attn_out, return_pair=use_add3_nq)
        else:
            o_part = attn.o_proj.quant_method.apply(attn.o_proj, attn_out)
            o_sp = _reduce_scatter_rows(o_part, group)

        # 4 & 5. Local [M/TP, H] Residual + Post-Attn RMSNorm + MLP + RS(BF16)
        if use_add3_nq and isinstance(o_sp, tuple):
            # Only the TP=2 ring returns a pair; it carries the full exchange.
            assert self._fused_add3_zs_norm_quant_op is not None
            o_own, o_full = o_sp
            residual, h2_q_sp, h2_s_sp = self._fused_add3_zs_norm_quant_op(
                o_own,
                o_full,
                residual,
                layer.post_attention_layernorm.weight,
                self.exchange.others_index,
            )
            dn_sp = self._mlp_ring_v2_tp2(
                mlp,
                None,
                prequant=(h2_q_sp, h2_s_sp),
                defer_add=defer_mlp_add,
            )
            return dn_sp, residual
        if use_fused_nq:
            assert isinstance(o_sp, torch.Tensor)
            assert self._fused_norm_quant_op is not None
            residual, h2_q_sp, h2_s_sp = self._fused_norm_quant_op(
                o_sp, residual, layer.post_attention_layernorm.weight
            )
            if use_ring_v2_tp2:
                dn_sp = self._mlp_ring_v2_tp2(
                    mlp,
                    None,
                    prequant=(h2_q_sp, h2_s_sp),
                    defer_add=defer_mlp_add,
                )
                return dn_sp, residual
            h2_q = _all_gather_rows(h2_q_sp, group)
            h2_s = _all_gather_rows(h2_s_sp.squeeze(-1), group).unsqueeze(-1)
            dn_part = self._apply_mlp_prequant(mlp, h2_q, h2_s)
            dn_sp = _reduce_scatter_rows(dn_part, group)
            return dn_sp, residual

        assert isinstance(o_sp, torch.Tensor)
        h2_sp, residual = layer.post_attention_layernorm(o_sp, residual)
        if use_ring_v2_tp2:
            dn_sp = self._mlp_ring_v2_tp2(
                mlp,
                h2_sp,
                defer_add=defer_mlp_add,
            )
            return dn_sp, residual

        h2_q_sp, h2_s_sp = _quantize_per_row_int8(h2_sp)
        h2_q = _all_gather_rows(h2_q_sp, group)
        h2_s = _all_gather_rows(h2_s_sp.squeeze(-1), group).unsqueeze(-1)
        dn_part = self._apply_mlp_prequant(mlp, h2_q, h2_s)
        dn_sp = _reduce_scatter_rows(dn_part, group)
        return dn_sp, residual
