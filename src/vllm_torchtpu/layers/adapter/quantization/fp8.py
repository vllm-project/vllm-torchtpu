# Copyright 2025 Google LLC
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
"""
FP8 quantization support for TPU.

This module provides TPU-compatible FP8 quantization for MoE models like
Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8. The target model uses FP8 e4m3fn
weights with block-wise scales (weight_block_size: [128, 128]).

== MoE Weights ==

The checkpoint stores FP8 weights with 2D block scales. At load time we
dequantize those weights, then requantize them into the runtime format used by
the TPU GMM kernel. By default the runtime rhs uses per-channel scales over the
contracting dimension.

== Linear Weights (attention projections) ==

The checkpoint stores FP8 weights with either block scales or tensor/channel
scales. At load time we dequantize those weights to float32, then requantize
them into the runtime FP8 layout consumed by the Pallas matmul bridge in
`vllm_torchtpu/layers/adapter/linear_common.py`. Activations are quantized
dynamically inside the bridge, except that TPU_FP8_LINEAR_W8A16_MAX_ROWS (off
by default) keeps bf16 activations (W8A16) for small token buckets on the
per-channel path with FP8 weights. By default the bridge dispatches to a pure-JAX
`dot_general`-based per-channel FP8 matmul (`xla_quantized_matmul`); setting
ENABLE_QUANTIZED_MATMUL_KERNEL=1 together with REQUANTIZE_BLOCK_SIZE selects
the blockwise Pallas kernel path instead.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from math import gcd
from typing import TYPE_CHECKING, Literal, cast

import torch
from jax.experimental.pallas import tpu as pltpu
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase, RoutedExperts
from vllm.model_executor.layers.linear import (
    LinearBase,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import (
    QuantizationMethods,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization import fp8 as vllm_fp8
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
    Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import is_layer_skipped
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.reload.layerwise import (
    initialize_online_processing,
)
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.dcp import get_dcp_group
from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
    config as streamidx_config,
)
from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
    vllm_adapter as adaptive_moe,
)
from vllm_torchtpu.kernels.quantized_matmul.fp8_skinny import TUNED, padded_n
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
    optimization_barrier_op,
)
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
    quantize_native_fp4_kmajor,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    DCP_ROWS_ATTR,
    FP8_PALLAS_HBM_PIN_ATTR,
    FP8_PALLAS_N_ATTR,
    FP8_PALLAS_SCALE,
    FP8_PALLAS_SCHED_GROUP_ATTR,
    FP8_PALLAS_WEIGHT,
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
    get_fp8_linear_pallas_op,
    prequantized_matmul,
    quantized_matmul,
    quantized_matmul_pallas,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    PREQUANT_ATTR as _PREQUANT_ATTR,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.configs import (
    VllmQuantConfig,
    VllmQuantLinearConfig,
    should_quantize_on_load,
)
from vllm_torchtpu.layers.adapter.quantization.online_fp8 import (
    OnlineFp8Policy,
    map_online_fp8,
    quantize_online_fp8,
)
from vllm_torchtpu.layers.core.quant_methods import FP8, get_tpu_quant_method
from vllm_torchtpu.layers.core.quantization import dequantize_tensor, quantize_tensor
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tpu_info import get_chip_version
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

    from vllm_torchtpu.layers.adapter.quantization.configs import (
        TpuLinear,
        TpuRoutedExperts,
    )

logger = init_logger(__name__)

_PROCESSED_ATTR = "_already_called_process_weights_after_loading"


def _first_processing_call(layer: torch.nn.Module) -> bool:
    """vLLM's layerwise loader processes a layer, then calls again after loading."""
    if getattr(layer, _PROCESSED_ATTR, False):
        return False
    setattr(layer, _PROCESSED_ATTR, True)
    return True


_MOE_REQUANT_WEIGHT_DTYPES = {
    "float8_e4m3fn": torch.float8_e4m3fn,
    "int8": torch.int8,
}
if hasattr(torch, "float8_e5m2"):
    _MOE_REQUANT_WEIGHT_DTYPES["float8_e5m2"] = torch.float8_e5m2
if hasattr(torch, "float4_e2m1fn_x2"):
    _MOE_REQUANT_WEIGHT_DTYPES["fp4"] = torch.float4_e2m1fn_x2
    _MOE_REQUANT_WEIGHT_DTYPES["float4_e2m1fn"] = torch.float4_e2m1fn_x2

_concat_fp4_ops: dict[int, object] = {}


def _is_mtp_moe_layer(prefix: str) -> bool:
    return prefix.startswith("mtp.") or ".mtp." in prefix


def _build_concat_fp4_fn(arity: int):
    import inspect

    import jax
    import jax.numpy as jnp

    def _concat_fn(*xs):
        return jnp.concatenate(xs, axis=0)

    _concat_fn.__name__ = f"_fp4_concat_experts_{arity}"
    _concat_fn.__qualname__ = f"_fp4_concat_experts_{arity}"
    _concat_fn.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=[
            inspect.Parameter(
                f"x{i}",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=jax.Array,
            )
            for i in range(arity)
        ],
        return_annotation=jax.Array,
    )
    _concat_fn.__annotations__ = {
        **{f"x{i}": jax.Array for i in range(arity)},
        "return": jax.Array,
    }
    return _concat_fn


def _concat_fp4_experts(chunks: list[torch.Tensor]) -> torch.Tensor:
    from torch_tpu._internal import pallas

    arity = len(chunks)
    op = _concat_fp4_ops.get(arity)
    if op is None:
        op = pallas.jax_op(
            f"pallas::fp4_concat_experts_{arity}",
            _build_concat_fp4_fn(arity),
        )
        _concat_fp4_ops[arity] = op
    return op(*chunks)  # type: ignore[misc]


LinearQuantConfig = tuple[str, torch.dtype, int | None, bool]

# Marks an FP8 attention `o_proj` whose input is the attention-output relayout,
# and holds the fence op for it. `tag_attn_out_relayout_projections` sets it
# once the weights are loaded (`patch_attn_out_relayout_tags` runs it after
# every model load), and `VllmFp8LinearMethodTPU.apply` reads it at trace time
# and passes the layer input through the op. The op is built when the layer is
# tagged because Dynamo cannot trace building it. It changes XLA fusion only:
# the relayout stays in `bf16` instead of being widened to `f32`, and the
# quantized values are the same.
ATTN_OUT_FENCE_OP_ATTR = "_tpu_attn_out_fence_op"


def _dequantize_fp8_linear(
    weight: torch.Tensor,
    *,
    weight_scale: torch.Tensor | None,
    weight_scale_inv: torch.Tensor | None,
    block_quant: bool,
    weight_block_size: tuple[int, int] | None,
    logical_widths: list[int] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize FP8 linear weights."""
    weight_f = weight.to(out_dtype)

    if block_quant:
        assert weight_scale_inv is not None
        assert weight_block_size is not None
        block_h, block_w = weight_block_size

        out_dim, in_dim = weight_f.shape
        if out_dim % block_h == 0 and in_dim % block_w == 0:
            weight_f = weight_f.reshape(
                out_dim // block_h, block_h, in_dim // block_w, block_w
            )
            weight_f = weight_f * weight_scale_inv.to(out_dtype).unsqueeze(1).unsqueeze(
                3
            )
            weight_f = weight_f.reshape(out_dim, in_dim)
        else:
            scales = (
                weight_scale_inv.to(out_dtype)
                .repeat_interleave(block_h, dim=0)
                .repeat_interleave(block_w, dim=1)
            )
            weight_f = weight_f * scales[:out_dim, :in_dim]
    else:
        assert weight_scale is not None
        scales = weight_scale.to(out_dtype)
        if (
            scales.numel() > 1
            and logical_widths is not None
            and scales.numel() == len(logical_widths)
        ):
            scales = (
                scales.cpu()
                .repeat_interleave(torch.tensor(logical_widths))
                .unsqueeze(1)
                .to(scales.device)
            )
        weight_f = weight_f * scales

    return weight_f


def _get_moe_quant_config(
    log_prefix: str,
    *,
    force_fp8: bool = False,
) -> tuple[str, torch.dtype, int | None]:
    """Parse MoE quantization env vars and return (dtype_name, dtype, block_size)."""
    if force_fp8:
        return "float8_e4m3fn", torch.float8_e4m3fn, None
    if desired_quant_dtype_from_env := envs.MOE_REQUANTIZE_WEIGHT_DTYPE:
        desired_quant_dtype = desired_quant_dtype_from_env
    else:
        desired_quant_dtype = "float8_e4m3fn"

    requant_block_size = None
    if requant_block_size_from_env := envs.MOE_REQUANTIZE_BLOCK_SIZE:
        requant_block_size = (
            int(requant_block_size_from_env) if requant_block_size_from_env else None
        )

    requant_dtype = _MOE_REQUANT_WEIGHT_DTYPES.get(desired_quant_dtype)
    if requant_dtype is None:
        supported = ", ".join(sorted(_MOE_REQUANT_WEIGHT_DTYPES))
        raise ValueError(
            "Unsupported MOE_REQUANTIZE_WEIGHT_DTYPE="
            f"{desired_quant_dtype!r}. Supported values: {supported}."
        )

    msg = f"{log_prefix} to {desired_quant_dtype}"
    if requant_block_size is not None:
        msg += f" with block size {requant_block_size}"
    logger.info_once(msg)

    return desired_quant_dtype, requant_dtype, requant_block_size


def _get_linear_quant_config(
    linear_config: VllmQuantLinearConfig | None,
) -> LinearQuantConfig:
    """Parse dense-linear quantization settings from env-gated overrides.

    Reads ENABLE_QUANTIZED_MATMUL_KERNEL, REQUANTIZE_BLOCK_SIZE, and
    REQUANTIZE_WEIGHT_DTYPE (either from `linear_config` or `envs`) and
    validates that the kernel-gate / block-size combination is coherent.
    """
    enable_quantized_matmul_kernel = (
        linear_config.enable_quantized_matmul_kernel
        if linear_config is not None
        else envs.ENABLE_QUANTIZED_MATMUL_KERNEL
    )
    requant_block_size = (
        linear_config.requant_block_size
        if linear_config is not None
        else envs.REQUANTIZE_BLOCK_SIZE
    )
    desired_quant_dtype = (
        linear_config.requant_weight_dtype
        if linear_config is not None
        else envs.REQUANTIZE_WEIGHT_DTYPE
    )

    if enable_quantized_matmul_kernel and not requant_block_size:
        raise ValueError(
            "You should set REQUANTIZE_BLOCK_SIZE to enable quantized matmul "
            "kernel. Please set the value or disable the quantized matmul "
            "kernel."
        )
    if not enable_quantized_matmul_kernel and requant_block_size:
        raise ValueError(
            "Blockwise quantization is supported by quantized matmul kernel. "
            "Please enable quantized_matmul_kernel or unset the quantize "
            "block size to trigger XLA per-channel quantization."
        )

    requant_dtype = _MOE_REQUANT_WEIGHT_DTYPES.get(desired_quant_dtype)
    if requant_dtype is None:
        supported = ", ".join(sorted(_MOE_REQUANT_WEIGHT_DTYPES))
        raise ValueError(
            "Unsupported REQUANTIZE_WEIGHT_DTYPE="
            f"{desired_quant_dtype!r}. Supported values: {supported}."
        )

    return (
        desired_quant_dtype,
        requant_dtype,
        requant_block_size,
        enable_quantized_matmul_kernel,
    )


def _format_linear_scale_for_runtime(
    weight_scale: torch.Tensor,
    *,
    blockwise_kernel: bool,
) -> torch.Tensor:
    """Reshape `weight_scale` to the layout expected by the matmul bridge.

    - Blockwise path: gmm_v2 expects `[1, n_in_blocks, 1, n_out]` (its
      `[size_group, num_blocks, 1, out_size]` rhs_scale, single group). The
      requantizer produces `[n_out, n_in_blocks]`, so transpose and add both
      the singleton middle axis and the leading group axis.
    - XLA per-channel path: kernel expects a 1-D `[n_out]` scale, so drop
      a trailing singleton dim if present. Layout independent -- the scale is
      per output channel either way.
    """
    weight_scale = weight_scale.to(torch.float32).contiguous()
    if blockwise_kernel:
        # quantize_tensor returns [n_out, n_blocks]; gmm_v2 wants
        # [1, n_blocks, 1, n_out].
        weight_scale = (
            weight_scale.transpose(0, 1).contiguous().unsqueeze(1).unsqueeze(0)
        )
    elif weight_scale.ndim == 2 and weight_scale.shape[-1] == 1:
        weight_scale = weight_scale.squeeze(-1).contiguous()
    return weight_scale


def _process_fp8_linear_weights(
    layer: TpuLinear,
    *,
    block_quant: bool,
    weight_block_size: tuple[int, int] | None,
    linear_config: VllmQuantLinearConfig | None,
    linear_quant_config: LinearQuantConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, str, int | None]:
    """Convert checkpoint FP8 dense linear weights to the runtime FP8 layout.

    Dequantizes the checkpoint weight to float32 (collapsing per-block or
    per-tensor scales), then requantizes to the runtime dtype/block-size
    chosen by the env gates, and formats the scale tensor to the shape the
    matmul bridge expects.
    """
    if linear_quant_config is None:
        linear_quant_config = _get_linear_quant_config(linear_config)
    desired_quant_dtype, requant_dtype, requant_block_size, blockwise_kernel = (
        linear_quant_config
    )

    weight_scale = layer.weight_scale.data if hasattr(layer, "weight_scale") else None
    weight_scale_inv = (
        layer.weight_scale_inv.data if hasattr(layer, "weight_scale_inv") else None
    )

    weight_f = _dequantize_fp8_linear(
        layer.weight.data,
        weight_scale=weight_scale,
        weight_scale_inv=weight_scale_inv,
        block_quant=block_quant,
        weight_block_size=weight_block_size,
        logical_widths=layer.logical_widths,
        out_dtype=torch.float32,
    )
    if (
        getattr(layer, DCP_ROWS_ATTR, False)
        and not getattr(layer, WEIGHT_FLIPPED_ATTR, False)
        # The path's activation quant (lse_rescale_quantize) is float8 only.
        and requant_dtype.is_floating_point
    ):
        # The DCP group's rows, quantized once per output channel over the
        # whole K from the checkpoint: requantizing the shards would round twice.
        group = get_dcp_group()
        assert group is not None
        w, s = quantize_tensor(
            group.all_gather(weight_f, dim=1), quant_dtype=requant_dtype, axis=-1
        )
        layer.weight_dcp = fresh_buffer(w.transpose(0, 1))  # canonical (k, n)
        layer.weight_scale_dcp = fresh_buffer(s.reshape(-1))
    if requant_block_size is not None and weight_f.shape[-1] < requant_block_size:
        # Sub-block TP partition along the contracting dimension (e.g. RowParallel
        # down_proj with input_size_per_partition=64 < 128 at TP=16) has a single
        # sub-block per output channel; fall back to per-channel XLA matmul.
        requant_block_size = None
        blockwise_kernel = False
    weight, weight_scale = quantize_tensor(
        weight_f,
        quant_dtype=requant_dtype,
        axis=-1,
        block_size=requant_block_size,
    )
    weight_scale = _format_linear_scale_for_runtime(
        weight_scale,
        blockwise_kernel=blockwise_kernel,
    )
    return weight.contiguous(), weight_scale, desired_quant_dtype, requant_block_size


def _quantize_and_format_single_moe_weight(
    w: torch.Tensor,
    *,
    name: str,
    quant_dtype: torch.dtype,
    block_size: int | None,
    activation: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a float32 MoE weight tensor to FP8 and format for the GMM kernel.

    Handles swigluoai deinterleaving (for w13), 128-alignment padding,
    block alignment validation, quantization, transpose, and scale reshaping.
    """
    if activation == "swigluoai" and name == "w13":
        w1 = w[:, ::2, :]
        w3 = w[:, 1::2, :]
        w = torch.cat([w1, w3], dim=1)

    if name == "w13":
        half = w.shape[1] // 2
        aligned_half = (half + 127) // 128 * 128
        if aligned_half != half:
            pad_w = w.new_zeros(w.shape[0], aligned_half - half, w.shape[2])
            w = torch.cat(
                [w[:, :half, :], pad_w, w[:, half:, :], pad_w], dim=1
            ).contiguous()
    elif name == "w2":
        inter = w.shape[2]
        aligned_inter = (inter + 127) // 128 * 128
        if aligned_inter != inter:
            pad_w = w.new_zeros(w.shape[0], w.shape[1], aligned_inter - inter)
            w = torch.cat([w, pad_w], dim=2).contiguous()

    is_fp4 = (
        hasattr(torch, "float4_e2m1fn_x2") and quant_dtype == torch.float4_e2m1fn_x2
    )
    if is_fp4 and block_size is None:
        block_size = 512

    if (
        is_fp4
        and block_size is not None
        and w.shape[-1] < block_size
        and block_size % w.shape[-1] == 0
        and w.shape[-1] % 128 == 0
    ):
        # Under MoE tensor parallelism (e.g. w2 with I = 2048 / 16 = 128 < 512),
        # each TP rank holds a single lane-aligned sub-block of the contracting
        # dimension; quantize over that rank's full contracting slice.
        block_size = w.shape[-1]

    if block_size is not None and w.shape[-1] % block_size != 0:
        raise ValueError(
            f"Unsupported MoE quantization: {name} contracting "
            f"dimension {w.shape[-1]} is not divisible by "
            f"block_size={block_size}."
        )

    if is_fp4:
        assert block_size is not None
        pack_for_gmm = not (
            (envs.USE_MOE_FUSED_EP_KERNEL and envs.MOE_FUSED_EP_ENABLE_W4A8)
            or envs.USE_MOE_TP_DECODE_NVFP4_KERNEL
            or envs.FUSED_MOE_PREFILL_NVFP4_KERNEL
        )
        w_kmajor = fresh_buffer(w.transpose(1, 2).contiguous())
        del w
        w_fp4, w_scale = quantize_native_fp4_kmajor(
            w_kmajor, block=block_size, pack=pack_for_gmm
        )
        del w_kmajor
        return w_fp4, fresh_buffer(w_scale.contiguous())

    w, w_scale = quantize_tensor(
        w, quant_dtype=quant_dtype, axis=-1, block_size=block_size
    )

    w = w.transpose(1, 2).contiguous()

    # Reshape scales for GMM kernel.
    # The `unsqueeze(2)` view is backed by the 3-D scale buffer, which
    # torch_tpu would re-materialize as a per-step `tt_jit_as_strided`
    # program at the GMM `pallas.jax_op` boundary. `fresh_buffer` gives the
    # persistent parameter a plain 4-D buffer of its own.
    if w_scale is not None:
        s = w_scale.transpose(1, 2).contiguous().to(torch.float32)
        w_scale = fresh_buffer(s.unsqueeze(2))

    return w, w_scale


def _requantize_expert_chunks(
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    dequantize: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    zero_padding: Callable[[torch.Tensor], None] | None,
    **format_kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dequantize, requantize and format ``weight`` a few experts at a time.

    The float32 copy of a whole expert tensor can be several times the
    device memory left after loading (one layer of a 160-expert model with
    no expert parallelism is 4.7 GB in FP8), so every chunk is materialized
    before the next one starts and only the quantized results are
    concatenated.
    One concatenation joins the chunks rather than slice writes into a
    preallocated tensor: on TPU an in-place slice write is a program that
    rewrites the whole tensor, once per chunk.
    """
    num_experts = weight.shape[0]
    per_expert = weight[0].numel() * 4
    is_fp4_target = (
        hasattr(torch, "float4_e2m1fn_x2")
        and format_kwargs.get("quant_dtype") == torch.float4_e2m1fn_x2
    )
    unpacked_fp4_target = is_fp4_target and (
        (envs.USE_MOE_FUSED_EP_KERNEL and envs.MOE_FUSED_EP_ENABLE_W4A8)
        or envs.USE_MOE_TP_DECODE_NVFP4_KERNEL
        or envs.FUSED_MOE_PREFILL_NVFP4_KERNEL
    )
    chunk_budget = (
        (2 << 30) if unpacked_fp4_target else envs.TPU_MOE_REQUANT_CHUNK_BYTES
    )
    per_chunk = max(1, chunk_budget // per_expert)
    weights, scales = [], []
    for start in range(0, num_experts, per_chunk):
        end = min(start + per_chunk, num_experts)
        fp32 = dequantize(
            weight[start:end], None if scale is None else scale[start:end]
        )
        if zero_padding is not None:
            zero_padding(fp32)
        w, w_scale = _quantize_and_format_single_moe_weight(fp32, **format_kwargs)
        del fp32
        if per_chunk < num_experts and w.device.type == "tpu":
            synchronize_tensors([w] if w_scale is None else [w, w_scale])
        weights.append(w)
        scales.append(w_scale)
    if len(weights) == 1:
        return weights[0], scales[0]
    use_fp4_concat = is_fp4_target and weights[0].dtype != torch.uint8
    w = _concat_fp4_experts(weights) if use_fp4_concat else torch.cat(weights, dim=0)
    w_scale = None if scales[0] is None else torch.cat(scales, dim=0)
    return w, w_scale


def _quantize_and_format_moe_weights(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    quant_dtype: torch.dtype,
    block_size: int | None,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize float32 MoE weights to FP8 and format for the GMM kernel.

    Handles block alignment validation, quantization, swigluoai
    deinterleaving, transpose, and scale reshaping.
    """
    w13, w13_scale = _quantize_and_format_single_moe_weight(
        w13,
        name="w13",
        quant_dtype=quant_dtype,
        block_size=block_size,
        activation=activation,
    )
    w2, w2_scale = _quantize_and_format_single_moe_weight(
        w2,
        name="w2",
        quant_dtype=quant_dtype,
        block_size=block_size,
        activation=activation,
    )
    return w13, w13_scale, w2, w2_scale


def _release_param_storage(param: torch.nn.Parameter | None) -> None:
    """Release a replaced Parameter's backing buffer immediately.

    vLLM's ``load_weights`` builds ``params_dict = dict(self.named_parameters())``
    before streaming checkpoint shards, keeping Python references to the initial
    ``Parameter`` wrappers until the last shard finishes. Detaching ``.data`` to
    an empty CPU stub drops the old FP8/BF16 device buffer as soon as its chunked
    requantization completes.
    """
    if param is not None and param.data.numel() > 1:
        param.data = torch.empty((1,), dtype=param.data.dtype, device=param.data.device)


def _process_fp8_moe_weights(
    layer: TpuRoutedExperts,
    *,
    weight_block_size: tuple[int, int] | None = None,
    activation: str,
    force_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str, int | None]:
    """Dequantize and requantize FP8 MoE weights for the TPU GMM kernel.

    Returns (w13_weight, w13_scale, w2_weight, w2_scale,
             requant_dtype_name, requant_block_size).
    """
    desired_quant_dtype, requant_dtype, requant_block_size = _get_moe_quant_config(
        "[MoE requantization]: re-quantizing MoE weights",
        force_fp8=force_fp8,
    )
    if (
        hasattr(torch, "float4_e2m1fn_x2")
        and requant_dtype == torch.float4_e2m1fn_x2
        and requant_block_size is None
    ):
        requant_block_size = 512

    # Dequantize from checkpoint FP8 to float32
    w13_scale_param = getattr(
        layer, "w13_weight_scale_inv", getattr(layer, "w13_weight_scale", None)
    )
    w2_scale_param = getattr(
        layer, "w2_weight_scale_inv", getattr(layer, "w2_weight_scale", None)
    )
    if w13_scale_param is None or w2_scale_param is None:
        raise ValueError(
            "Missing MoE weight scale parameters (expected w13_weight_scale_inv or "
            "w13_weight_scale)"
        )

    padded_intermediate = layer.moe_config.intermediate_size_per_partition
    unpadded_intermediate = layer.moe_config.intermediate_size_per_partition_unpadded
    needs_padding = padded_intermediate != unpadded_intermediate
    local_real = padded_intermediate
    if needs_padding:
        assert unpadded_intermediate is not None
        local_real = unpadded_intermediate

    if weight_block_size is not None:
        # Validate block alignment without retaining local tensor references.
        block_h, block_w = weight_block_size
        for name, weight_shape in (
            ("w13_weight", layer.w13_weight.shape),
            ("w2_weight", layer.w2_weight.shape),
        ):
            _, out_dim, in_dim = weight_shape
            if out_dim % block_h != 0 or in_dim % block_w != 0:
                raise ValueError(
                    "FP8 block quantized MoE weights must be divisible by the "
                    f"checkpoint block size, got {name}.shape={tuple(weight_shape)} "
                    f"and block_size={weight_block_size}."
                )

    zero_w13 = zero_w2 = None
    if needs_padding and local_real < padded_intermediate:

        def zero_w13(w13_fp32: torch.Tensor) -> None:
            w13_fp32[:, local_real:padded_intermediate, :] = 0
            w13_fp32[
                :, padded_intermediate + local_real : 2 * padded_intermediate, :
            ] = 0

        def zero_w2(w2_fp32: torch.Tensor) -> None:
            w2_fp32[:, :, local_real:padded_intermediate] = 0

    # _requantize_expert_chunks types the scale as optional.
    if weight_block_size is not None:

        def dequantize_w13(
            w_q: torch.Tensor, scale: torch.Tensor | None
        ) -> torch.Tensor:
            assert scale is not None
            return dequantize_tensor(w_q, scale, axis=(1, 2), out_dtype=torch.float32)

        dequantize_w2 = dequantize_w13
    else:

        def dequantize_w13(
            w_q: torch.Tensor, scale: torch.Tensor | None
        ) -> torch.Tensor:
            assert scale is not None
            w_q = w_q.to(torch.float32)
            s13 = scale.to(torch.float32)
            if s13.ndim == 2 and s13.shape[1] == 2:
                half = w_q.shape[1] // 2
                s13 = s13.repeat_interleave(half, dim=1).unsqueeze(-1)
            elif s13.ndim == 2 and s13.shape[1] == w_q.shape[1]:
                s13 = s13.unsqueeze(-1)
            elif s13.ndim == 1:
                s13 = s13.view(-1, 1, 1)
            return w_q * s13

        def dequantize_w2(
            w_q: torch.Tensor, scale: torch.Tensor | None
        ) -> torch.Tensor:
            assert scale is not None
            w_q = w_q.to(torch.float32)
            s2 = scale.to(torch.float32)
            if s2.ndim == 2 and s2.shape[1] == w_q.shape[1]:
                s2 = s2.unsqueeze(-1)
            elif s2.ndim == 1:
                s2 = s2.view(-1, 1, 1)
            return w_q * s2

    w13, w13_scale = _requantize_expert_chunks(
        layer.w13_weight.data,
        w13_scale_param.data,
        dequantize_w13,
        zero_w13,
        name="w13",
        quant_dtype=requant_dtype,
        block_size=requant_block_size,
        activation=activation,
    )
    assert w13_scale is not None
    if w13.device.type == "tpu":
        synchronize_tensors([w13, w13_scale], wait=True)
    _release_param_storage(layer.w13_weight)
    _release_param_storage(w13_scale_param)

    w2, w2_scale = _requantize_expert_chunks(
        layer.w2_weight.data,
        w2_scale_param.data,
        dequantize_w2,
        zero_w2,
        name="w2",
        quant_dtype=requant_dtype,
        block_size=requant_block_size,
        activation=activation,
    )
    assert w2_scale is not None
    if w2.device.type == "tpu":
        synchronize_tensors([w2, w2_scale], wait=True)
    _release_param_storage(layer.w2_weight)
    _release_param_storage(w2_scale_param)

    return w13, w13_scale, w2, w2_scale, desired_quant_dtype, requant_block_size


def _quantize_bf16_moe_weights(
    layer: TpuRoutedExperts,
    *,
    activation: str,
    force_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str, int | None]:
    """Quantize BF16 MoE weights to FP8 for the TPU GMM kernel.

    Same output format as _process_fp8_moe_weights but starts from BF16
    weights instead of dequantizing from FP8 first.
    """
    desired_quant_dtype, requant_dtype, requant_block_size = _get_moe_quant_config(
        "[MoE online FP8]: quantizing BF16 MoE weights",
        force_fp8=force_fp8,
    )
    if (
        hasattr(torch, "float4_e2m1fn_x2")
        and requant_dtype == torch.float4_e2m1fn_x2
        and requant_block_size is None
    ):
        requant_block_size = (
            64
            if (envs.USE_MOE_FUSED_EP_KERNEL and envs.MOE_FUSED_EP_ENABLE_W4A8)
            else 128
        )

    def to_fp32(w: torch.Tensor, _scale: torch.Tensor | None) -> torch.Tensor:
        return w.to(torch.float32)

    w13, w13_scale = _requantize_expert_chunks(
        layer.w13_weight.data,
        None,
        to_fp32,
        None,
        name="w13",
        quant_dtype=requant_dtype,
        block_size=requant_block_size,
        activation=activation,
    )
    assert w13_scale is not None
    if w13.device.type == "tpu":
        synchronize_tensors([w13, w13_scale], wait=True)
    _release_param_storage(layer.w13_weight)

    w2, w2_scale = _requantize_expert_chunks(
        layer.w2_weight.data,
        None,
        to_fp32,
        None,
        name="w2",
        quant_dtype=requant_dtype,
        block_size=requant_block_size,
        activation=activation,
    )
    assert w2_scale is not None
    if w2.device.type == "tpu":
        synchronize_tensors([w2, w2_scale], wait=True)
    _release_param_storage(layer.w2_weight)
    return w13, w13_scale, w2, w2_scale, desired_quant_dtype, requant_block_size


@register_quantization_config(get_tpu_quant_method(FP8))
class VllmFp8Config(Fp8Config, VllmQuantConfig):
    """Native "fp8" quant_method config.

    Also constructed directly (bypassing from_config) by
    VllmCompressedTensorsConfig in compressed_tensors.py, which adapts a
    matched compressed-tensors FP8 scheme into an instance of this class to
    reuse its dequant/requant runtime path.
    """

    # Set only on configs built from a compressed-tensors FP8 scheme.
    is_channel_quant: bool

    def __init__(
        self,
        is_checkpoint_fp8_serialized: bool = False,
        activation_scheme: str = "dynamic",
        ignored_layers: list[str] | None = None,
        weight_block_size: list[int] | None = None,
        store_dtype: str | None = None,
    ) -> None:
        if store_dtype is not None:
            raise NotImplementedError(
                "FP8 store_dtype is not supported by the TPU quantization path"
            )
        # vLLM v0.31 rejects online quantization in `Fp8Config` and moved it to
        # the `fp8_per_tensor` shorthand. The TPU path still quantizes BF16
        # checkpoints online through its own linear/MoE methods, so construct
        # the parent as serialized and restore the requested mode.
        super().__init__(
            is_checkpoint_fp8_serialized=True,
            activation_scheme=activation_scheme,
            ignored_layers=ignored_layers,
            weight_block_size=weight_block_size,
            store_dtype=store_dtype,
        )
        self.is_checkpoint_fp8_serialized = is_checkpoint_fp8_serialized

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return FP8

    @classmethod
    def from_config(cls, config: dict) -> VllmFp8Config:
        weight_block_size = config.get("weight_block_size")
        activation_scheme = config.get("activation_scheme", "dynamic")
        ignored_layers = cls.get_from_keys_or(config, ["ignored_layers"], None)
        store_dtype = cls.get_from_keys_or(config, ["store_dtype"], None)
        if not ignored_layers:
            ignored_layers = cls.get_from_keys_or(
                config, ["modules_to_not_convert"], None
            )
        return cls(
            is_checkpoint_fp8_serialized=True,
            activation_scheme=activation_scheme,
            weight_block_size=weight_block_size,
            ignored_layers=ignored_layers,
            store_dtype=store_dtype,
        )

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper) -> None:
        super().apply_vllm_mapper(hf_to_vllm_mapper)
        map_online_fp8(self, hf_to_vllm_mapper)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        base_method = self._get_checkpoint_quant_method(layer, prefix)
        return resolve_online_fp8(self, layer, prefix, base_method)

    def _get_checkpoint_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                    VllmUnquantizedConfig,
                )

                return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
            moe_config = self.get_moe_config(layer)
            return VllmFp8MoEMethodTPU(self, moe_config, prefix=prefix)

        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                    VllmUnquantizedConfig,
                )

                return VllmUnquantizedConfig.get_quant_method(self, layer, prefix)
            return VllmFp8LinearMethodTPU(self, self.get_linear_config(layer))

        if isinstance(layer, Attention):
            return None

        return None


class VllmFp8MoEMethodTPU(TpuMoEActivationMixin, Fp8MoEMethod):
    """
    TPU-native FP8 MoE method.

    Supports both FP8-serialized checkpoints (dequant → requant) and BF16
    checkpoints (online quantization to FP8 at load time).

    Uses is_monolithic=True so vLLM's DefaultMoERunner calls
    apply_monolithic(layer, x, router_logits) directly, bypassing the
    CUDA-only router.select_experts() path.
    """

    _use_adaptive_fused_moe: bool = False
    _adaptive_fused_moe_op: torch.library.CustomOpDef | None = None

    def __init__(
        self,
        quant_config: Fp8Config,
        moe_config,
        weight_scale_name: Literal["weight_scale", "weight_scale_inv"] | None = None,
        *,
        prefix: str = "",
    ):
        FusedMoEMethodBase.__init__(self, moe_config)
        self.quant_config = quant_config
        self.prefix = prefix
        self.weight_block_size = quant_config.weight_block_size
        self.block_quant = self.weight_block_size is not None
        # Native fp8 checkpoints name block scales `weight_scale_inv`.
        if weight_scale_name is None:
            weight_scale_name = (
                "weight_scale_inv" if self.block_quant else "weight_scale"
            )
        self.weight_scale_name = weight_scale_name
        # Native allocation/loading reads these states in vLLM 0.29.
        # maybe_roundup_sizes refines them when a TP shard is smaller than a
        # checkpoint block.
        self.moe_block_shape = self.weight_block_size
        self.weight_scale_refine = None
        # vLLM types this as a GPU MoE backend; TPU uses none.
        # pyrefly: ignore[bad-assignment]
        self.fp8_backend = None
        vllm_config = get_current_vllm_config_or_none()
        self._dummy_load = (
            vllm_config is not None and vllm_config.load_config.load_format == "dummy"
        )

    @property
    def supports_internal_mk(self) -> bool:
        """Whether this method owns the DP/EP dispatch and combine.

        vLLM brackets `apply_monolithic` with an all-gather and a
        reduce-scatter unless the method claims them
        (`MoERunner.do_naive_dispatch_combine`). Three independent paths claim
        them, and any one alone has to suppress vLLM's pair:

        - chunk pipelining stages the same two collectives itself so they
          overlap the compute;
        - fp8 all-gather quantizes the activations before the gather, which
          is only ours to do if we are the one issuing it;
        - the fused EP kernel does the exchange inside its own program.

        The fused half asks `fused_moe_ep_supported` about this method, not
        `envs.USE_MOE_FUSED_EP_KERNEL`: the env var only says the operator
        asked for the kernel, while `prebuild_fused_moe_ep` is what decides
        whether this layer was actually armed. Claiming ownership on the
        request would strip vLLM's collectives in every configuration prebuild
        refuses -- TP, over the SMEM bound, under the token threshold, or
        a weight or routing layout the kernel cannot serve.
        """
        from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
        from vllm_torchtpu.layers.adapter.moe_tp_decode_nvfp4 import (
            moe_tp_decode_nvfp4_owns_dp_collectives,
        )

        return (
            enable_pipelined_collective_and_compute()
            or fused_moe_ep_supported(self)
            or adaptive_moe.adaptive_fused_moe_supported(self)
            or moe_tp_decode_nvfp4_owns_dp_collectives(self)
            or envs.TPU_MOE_FP8_ALL_GATHER
        )

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config,
    ) -> tuple[int, int]:
        hidden_size, intermediate_size_per_partition = Fp8MoEMethod.maybe_roundup_sizes(
            self,
            hidden_size,
            intermediate_size_per_partition,
            act_dtype,
            moe_parallel_config,
        )
        if self.quant_config.is_checkpoint_fp8_serialized and self.block_quant:
            assert self.weight_block_size is not None
            block_n, block_k = self.weight_block_size
            # Both dimensions occur as N and K across w13 and w2. A partial
            # final checkpoint block cannot be evenly TP-sharded by the
            # upstream scale loader. Without MoE TP, retain the existing
            # padded allocation and zero the unused tail after dequantizing.
            partial_block = any(
                self.moe.intermediate_size % block for block in (block_n, block_k)
            )
            if (
                hidden_size % block_n
                or hidden_size % block_k
                or (partial_block and moe_parallel_config.tp_size > 1)
            ):
                raise ValueError(
                    "FP8 MoE checkpoint dimensions must be divisible by "
                    f"block size {self.weight_block_size}; got hidden={hidden_size}, "
                    f"intermediate={self.moe.intermediate_size}"
                )
            if partial_block:
                block_size = max(block_n, block_k)
                intermediate_size_per_partition = (
                    (intermediate_size_per_partition + block_size - 1)
                    // block_size
                    * block_size
                )
            elif (
                intermediate_size_per_partition % block_n
                or intermediate_size_per_partition % block_k
            ):
                # Reuse RoutedExperts' lossless scale refinement before TP
                # slicing. The CUDA oracle requires blocks >=32; here these
                # blocks only serve load-time dequantization, so smaller grids
                # are valid too. Runtime formatting pads each logical shard
                # to 128 after dequantization, never before checkpoint slicing.
                block = gcd(block_n, block_k, intermediate_size_per_partition)
                self.moe_block_shape = [block, block]
                self.weight_scale_refine = (block_n // block, block_k // block)
        return hidden_size, intermediate_size_per_partition

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        if not hasattr(layer, "has_bias") and hasattr(layer, "moe_config"):
            layer.has_bias = layer.moe_config.has_bias
        if self.quant_config.is_checkpoint_fp8_serialized:
            Fp8MoEMethod.create_weights(
                self,
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )
            if (
                getattr(self.quant_config, "is_channel_quant", False)
                and not self.block_quant
            ):
                # register_parameter() safely replaces the base class's
                # differently-shaped w13_weight_scale/w2_weight_scale below;
                # no need to delete them first.
                w13_scale_data = torch.ones(
                    num_experts,
                    2 * intermediate_size_per_partition,
                    1,
                    dtype=torch.float32,
                )
                w2_scale_data = torch.ones(
                    num_experts,
                    hidden_size,
                    1,
                    dtype=torch.float32,
                )
                w13_weight_scale = torch.nn.Parameter(
                    w13_scale_data, requires_grad=False
                )
                w2_weight_scale = torch.nn.Parameter(w2_scale_data, requires_grad=False)
                layer.register_parameter(
                    f"w13_{self.weight_scale_name}", w13_weight_scale
                )
                layer.register_parameter(
                    f"w2_{self.weight_scale_name}", w2_weight_scale
                )
                from vllm.model_executor.layers.fused_moe import (
                    FusedMoeWeightScaleSupported,
                )

                attrs = dict(extra_weight_attrs)
                attrs["quant_method"] = FusedMoeWeightScaleSupported.CHANNEL.value
                set_weight_attrs(w13_weight_scale, attrs)
                set_weight_attrs(w2_weight_scale, attrs)

            for param in [
                getattr(layer, "w13_weight", None),
                getattr(layer, "w2_weight", None),
                getattr(layer, "w13_weight_scale", None),
                getattr(layer, "w2_weight_scale", None),
                getattr(layer, "w13_weight_scale_inv", None),
                getattr(layer, "w2_weight_scale_inv", None),
            ]:
                if (
                    param is not None
                    and getattr(param, "weight_loader", None) is None
                    and hasattr(layer, "weight_loader")
                ):
                    param.weight_loader = layer.weight_loader
        else:
            from vllm_torchtpu.layers.adapter.quantization.unquantized import (
                VllmUnquantizedFusedMoEMethod,
            )

            with torch.device("meta") if self.uses_meta_device else nullcontext():
                VllmUnquantizedFusedMoEMethod.create_weights(
                    self,
                    layer,
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    params_dtype,
                    **extra_weight_attrs,
                )
            if self.uses_meta_device:
                initialize_online_processing(layer)

    @property
    def uses_meta_device(self) -> bool:  # pyrefly: ignore[bad-override]
        return (
            not self.quant_config.is_checkpoint_fp8_serialized
            and getattr(self, "_dummy_load", False)
            and not envs.TPU_EXPERT_PLACEMENT
        )

    @property
    def is_monolithic(self) -> bool:
        return True

    def requantize_moe_layer_weights(self, layer: torch.nn.Module) -> bool:
        """Requantize one RoutedExperts layer's weights and scales in place.

        Pure per-rank tensor conversion (no cross-rank collectives), so it may
        run either per layer during streaming load or at end-of-load. Returns
        False if the layer was already requantized.
        """
        if getattr(layer, "_tpu_moe_weights_requanted", None) is not None:
            return False
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        assert not self.moe.has_bias, "TPU FP8 MoE path does not support bias."

        if self.uses_meta_device and not _first_processing_call(layer):
            return

        self._use_adaptive_fused_moe = envs.MOE_FUSED_EP_KERNEL_IMPL == "adaptive"
        activation_str = self._set_tpu_activation(layer)

        is_mtp_layer = _is_mtp_moe_layer(self.prefix)
        force_fp8 = is_mtp_layer and not envs.VLLM_TPU_MOE_REQUANT_MTP
        is_fp8_serialized = self.quant_config.is_checkpoint_fp8_serialized
        if is_fp8_serialized:
            moe_block_shape = getattr(self, "moe_block_shape", self.weight_block_size)
            weight_block_size = (
                cast("tuple[int, int]", tuple(moe_block_shape))
                if moe_block_shape is not None
                else None
            )
            (w13, w13_scale, w2, w2_scale, requant_dtype_name, requant_block_size) = (
                _process_fp8_moe_weights(
                    layer,
                    weight_block_size=weight_block_size,
                    activation=activation_str,
                    force_fp8=force_fp8,
                )
            )
        else:
            (w13, w13_scale, w2, w2_scale, requant_dtype_name, requant_block_size) = (
                _quantize_bf16_moe_weights(
                    layer,
                    activation=activation_str,
                    force_fp8=force_fp8,
                )
            )

        # Remove placeholder checkpoint scales before assigning runtime inverse scales
        # to prevent nn.Module parameter re-assignment errors and free
        # state dict memory.
        # Note: RoutedExperts universally names its parameters w13 (gate+up) and
        # w2 (down); hasattr is True for serialized FP8 checkpoints and False for
        # unquantized BF16.
        if hasattr(layer, f"w13_{self.weight_scale_name}"):
            delattr(layer, f"w13_{self.weight_scale_name}")
        if hasattr(layer, f"w2_{self.weight_scale_name}"):
            delattr(layer, f"w2_{self.weight_scale_name}")

        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w13_weight_scale_inv = torch.nn.Parameter(w13_scale, requires_grad=False)
        layer.w2_weight_scale_inv = torch.nn.Parameter(w2_scale, requires_grad=False)

        # Eagerly materialize weights to avoid OOM during vLLM memory probing.
        # Without this, lazy tensors accumulate and the profiling run OOMs.
        if layer.w13_weight.device.type == "tpu":
            synchronize_tensors(
                [
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.w13_weight_scale_inv,
                    layer.w2_weight_scale_inv,
                ]
            )

        scale_desc = (
            "per-channel" if requant_block_size is None else str(requant_block_size)
        )
        logger.info_once(
            "FP8 weights transposed for GMM kernel: "
            f"w13={list(layer.w13_weight.shape)}, "
            f"w2={list(layer.w2_weight.shape)}, "
            f"w13_scale={list(layer.w13_weight_scale_inv.shape)}, "
            f"w2_scale={list(layer.w2_weight_scale_inv.shape)}, "
            f"requant_block_size={scale_desc}"
        )
        layer._tpu_moe_weights_requanted = (
            requant_dtype_name,
            requant_block_size,
            scale_desc,
        )
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """
        Process MoE weights into the runtime FP8/FP4 layout and prebuild ops.
        """
        assert isinstance(layer, RoutedExperts)
        layer = cast("TpuRoutedExperts", layer)
        self.requantize_moe_layer_weights(layer)
        self._use_adaptive_fused_moe = envs.MOE_FUSED_EP_KERNEL_IMPL == "adaptive"
        activation_str = self._tpu_activation_str
        assert activation_str is not None
        is_mtp_layer = _is_mtp_moe_layer(self.prefix)
        requant_dtype_name, requant_block_size, scale_desc = (
            layer._tpu_moe_weights_requanted
        )
        if layer.moe_config.moe_parallel_config.use_ep:
            moe_routing.validate_linear_ep_placement(layer)
        moe_routing.register_experts_start_buffer(layer, device=layer.w13_weight.device)
        if self._use_adaptive_fused_moe:
            self._adaptive_fused_moe_op = adaptive_moe.prebuild_adaptive_fused_moe(
                layer,
                topk=layer.moe_config.experts_per_token,
                renormalize=layer.renormalize,
                activation=activation_str,
            )
            return
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            FUSED_MOE_EP_OP_ATTR,
            prebuild_fused_moe_ep,
            register_fused_scale_buffers,
            register_score_bias_buffer,
        )

        is_fp4_weight = (
            hasattr(torch, "float4_e2m1fn_x2")
            and layer.w13_weight.dtype == torch.float4_e2m1fn_x2
        )
        is_packed_fp4_weight = layer.w13_weight.dtype == torch.uint8
        if is_packed_fp4_weight:
            import jax.numpy as jnp

            self._rhs_quant_dtype = jnp.float4_e2m1fn
        else:
            self._rhs_quant_dtype = None
        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=layer.moe_config.moe_parallel_config.use_ep,
            rhs_quant_dtype=self._rhs_quant_dtype,
        )
        if is_mtp_layer and not envs.VLLM_TPU_MOE_REQUANT_MTP:
            setattr(self, FUSED_MOE_EP_OP_ATTR, None)
            return

        # Resolve the EP mesh here, not on the first forward: it maps ranks to
        # TPU device ids with an all_gather_object, and Dynamo cannot trace a
        # collective inside the compiled graph. The result is recorded on this
        # method, which vLLM builds one of per MoE layer, so a layer the kernel
        # cannot serve is refused on its own rather than for the process.
        _ep_op = prebuild_fused_moe_ep(
            layer,
            topk=layer.moe_config.experts_per_token,
            renormalize=layer.renormalize,
            activation=activation_str,
            weight_format="fp4" if is_fp4_weight else "fp8",
            rhs_qb=requant_block_size if is_fp4_weight else None,
        )
        setattr(self, FUSED_MOE_EP_OP_ATTR, _ep_op)
        if _ep_op is not None:
            # Stage the bias, exactly as the nvfp4 and mxfp4 methods do. This
            # is the other half of the arity contract: `_routing_config`
            # decides the op's operand count from
            # `layer.e_score_correction_bias`, while the call site reads the
            # STAGED buffer via `score_bias_operand`. Register nothing and the
            # two disagree -- the op is built with eight operands and
            # `fused_moe_ep` takes its `score_bias is None` branch and passes
            # seven, which Dynamo rejects with `missing value for argument
            # 'score_bias'`. Passing the operand at the call site is not
            # sufficient on its own; it has to exist.
            register_score_bias_buffer(layer)
            if is_fp4_weight:
                register_fused_scale_buffers(layer)
                logger.info_once("FP8->FP4 fused EP W4A8 enabled: block-%s", scale_desc)

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass using TPU-native GMM kernel with FP8 weights."""
        # vLLM passes x_scale only for input it quantized before the PCP
        # gather, which this method does not request.
        assert x_scale is None, "TPU FP8 MoE takes unquantized input"
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )
        # The fused EP kernel takes this rank's own tokens and returns this
        # rank's own tokens: it routes, exchanges, computes and combines inside
        # one program. Keyed on the same predicate `supports_internal_mk` uses,
        # so ownership and the path that exercises it cannot disagree.
        if self._use_adaptive_fused_moe:
            return adaptive_moe.run_adaptive_fused_moe(
                self,
                x,
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight_scale_inv,
                router_logits,
            )

        # `score_bias_operand` is not optional, and omitting it is silent on
        # every model that does not have one. `prebuild_fused_moe_ep` builds
        # the op with an eighth operand exactly when the layer carries an
        # `e_score_correction_bias`, so a layer that has one and a call site
        # that does not pass it disagree on the op's arity and Dynamo refuses
        # the trace with `pallas::fused_moe_ep() is missing value for argument
        # 'score_bias'`. A biasless router -- plain softmax or sigmoid top-k --
        # takes the seven-argument call and matches, which is why the omission
        # survived here for as long as this path served only such models; a
        # `noaux_tc` router carries the bias and does not. The nvfp4 and mxfp4
        # methods already pass it.
        from vllm_torchtpu.layers.adapter.fused_moe_ep import (
            fused_moe_ep,
            fused_moe_ep_supported,
            score_bias_operand,
        )

        if fused_moe_ep_supported(self):
            w1_s = getattr(layer, "_tpu_fused_w13_scale", layer.w13_weight_scale_inv)
            w2_s = getattr(layer, "_tpu_fused_w2_scale", layer.w2_weight_scale_inv)
            return fused_moe_ep(
                self,
                x,
                layer.w13_weight,
                layer.w2_weight,
                w1_s,
                w2_s,
                router_logits,
                score_bias_operand(layer),
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )
        from vllm_torchtpu.layers.adapter.moe_tp_decode import (
            moe_tp_decode_forward,
            moe_tp_decode_supported,
        )

        if moe_tp_decode_supported(self):
            # Armed layer: the runner no longer runs the shared expert or the
            # all-reduce, so this returns the reduced shared + routed sum.
            return moe_tp_decode_forward(self, layer, x, router_logits)
        if envs.USE_MOE_TP_DECODE_NVFP4_KERNEL:
            from vllm_torchtpu.layers.adapter.moe_tp_decode_nvfp4 import (
                moe_tp_decode_nvfp4_forward,
                moe_tp_decode_nvfp4_supported,
            )

            if moe_tp_decode_nvfp4_supported(self):
                return moe_tp_decode_nvfp4_forward(self, layer, x, router_logits)
        # Step 1: Routing
        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )

        # Either reason to take the collectives from vLLM leaves the routing
        # tensors local here, still holding this rank's own tokens. (The third
        # reason, the fused EP kernel, returned above.)
        owns_collectives = moe_owns_collectives()

        if envs.TPU_MOE_SKIP_PADDED_TOKENS:
            topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
                topk_ids,
                topk_weights,
                is_local_tensor=owns_collectives,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

        # Step 2: EP global->local remap happens inside fused_moe_gmm via an
        # elementwise subtract from `experts_start` (scalar).
        kwargs = {
            "topk_weights_float32": self._tpu_topk_weights_float32,
            "hidden_states": x,
            "w1": layer.w13_weight,
            "w2": layer.w2_weight,
            "w1_scale": layer.w13_weight_scale_inv,
            "w2_scale": layer.w2_weight_scale_inv,
            "w1_bias": getattr(layer, "w13_bias", None),
            "w2_bias": getattr(layer, "w2_bias", None),
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "rhs_quant_dtype": getattr(self, "_rhs_quant_dtype", None),
        }
        if owns_collectives:
            return pipelined_fused_moe_gmm(
                **kwargs,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

        from vllm_torchtpu.layers.adapter.fused_moe_decode import (
            fused_moe_decode,
            fused_moe_decode_supported,
        )

        if fused_moe_decode_supported(self):
            # Armed layer: the runner no longer runs the shared expert or the
            # all-reduce, so this returns the reduced shared + routed sum.
            return fused_moe_decode(self, layer, x, topk_weights, topk_ids)

        return fused_moe_gmm(**kwargs)


def moe_owns_collectives() -> bool:
    """Whether the FP8 MoE takes its collectives from vLLM (the pipelined
    collective-and-compute path, or the FP8 all-gather). apply_monolithic then
    returns pipelined_fused_moe_gmm before the fused MoE decode branch, so the
    decode kernel must not arm such a layer."""
    return enable_pipelined_collective_and_compute() or envs.TPU_MOE_FP8_ALL_GATHER


class ChannelQuantScaleParameterTPU(ChannelQuantScaleParameter):
    def load_column_parallel_weight(self, loaded_weight: torch.Tensor):
        if loaded_weight.ndim == 1:
            loaded_weight = loaded_weight.view(-1, 1)
        super().load_column_parallel_weight(loaded_weight)

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs):
        if loaded_weight.ndim == 1:
            loaded_weight = loaded_weight.view(-1, 1)
        super().load_merged_column_weight(loaded_weight, **kwargs)

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs):
        if loaded_weight.ndim == 1:
            loaded_weight = loaded_weight.view(-1, 1)
        super().load_qkv_weight(loaded_weight, **kwargs)

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor, **kwargs):
        if loaded_weight.ndim == 1:
            loaded_weight = loaded_weight.view(-1, 1)
        assert self.data.shape == loaded_weight.shape
        self.data.copy_(loaded_weight)


class BlockQuantScaleParameterTPU(BlockQuantScaleParameter):
    """Block-quantized scale parameter that refines checkpoint block scales when
    a TP shard is smaller than the checkpoint quantization block size.

    For example, Qwen3.5-397B-A17B-FP8 has `shared_expert_intermediate_size=1024`
    and `weight_block_size=[128, 128]`. At TP=16 each shard has 64 rows/cols,
    which is half of a 128-element scale block. Refining the checkpoint scale grid
    by `(refine_n, refine_k) = (2, 1)` or `(1, 2)` via `repeat_interleave` before
    TP slicing gives every TP rank (and every merged `gate`/`up` sub-partition)
    its exact block scale.
    """

    def __init__(
        self,
        data: torch.Tensor,
        *,
        refine_n: int = 1,
        refine_k: int = 1,
        **kwargs,
    ):
        super().__init__(data=data, **kwargs)
        self._refine_n = refine_n
        self._refine_k = refine_k
        self._pre_refined = False

    @property
    def refine_n(self) -> int:
        return getattr(self, "_refine_n", 1)

    @property
    def refine_k(self) -> int:
        return getattr(self, "_refine_k", 1)

    def _maybe_refine(self, loaded_weight: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_pre_refined", False):
            return loaded_weight
        if self.refine_n > 1 and loaded_weight.ndim > self.output_dim:
            loaded_weight = loaded_weight.repeat_interleave(
                self.refine_n, dim=self.output_dim
            )
        if self.refine_k > 1 and loaded_weight.ndim > self.input_dim:
            loaded_weight = loaded_weight.repeat_interleave(
                self.refine_k, dim=self.input_dim
            )
        return loaded_weight

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor):
        loaded_weight = self._maybe_refine(loaded_weight)
        super().load_column_parallel_weight(loaded_weight)

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs):
        loaded_weight = self._maybe_refine(loaded_weight)
        super().load_merged_column_weight(loaded_weight, **kwargs)

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs):
        loaded_weight = self._maybe_refine(loaded_weight)
        super().load_qkv_weight(loaded_weight, **kwargs)

    def load_row_parallel_weight(self, loaded_weight: torch.Tensor, **kwargs):
        loaded_weight = self._maybe_refine(loaded_weight)
        super().load_row_parallel_weight(loaded_weight, **kwargs)


def _wrap_block_scale_weight_loader(weight_loader: Callable) -> Callable:
    """Ensure pre-fused checkpoint calls (`loaded_shard_id=None` or `tuple`)
    refine `loaded_weight` before `MergedColumnParallelLinear.weight_loader_v2`
    slices it using `layer.weight_block_size`.
    """
    if getattr(weight_loader, "_tpu_block_scale_wrapped", False):
        return weight_loader

    def _wrapped(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        *args,
        **kwargs,
    ):
        if isinstance(param, BlockQuantScaleParameterTPU) and (
            param.refine_n > 1 or param.refine_k > 1
        ):
            shard_id = args[0] if args else kwargs.get("loaded_shard_id")
            if shard_id is None or isinstance(shard_id, tuple):
                loaded_weight = param._maybe_refine(loaded_weight)
                param._pre_refined = True
                try:
                    return weight_loader(param, loaded_weight, *args, **kwargs)
                finally:
                    param._pre_refined = False
        return weight_loader(param, loaded_weight, *args, **kwargs)

    _wrapped._tpu_block_scale_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def _fp8_linear_pallas_selected(prefix: str) -> bool:
    """TPU_FP8_LINEAR_PALLAS is on and `prefix` ends with a listed site, "."-bounded."""
    if not envs.TPU_FP8_LINEAR_PALLAS or not prefix:
        return False
    for site in envs.TPU_FP8_LINEAR_PALLAS_SITES.split(","):
        site = site.strip()
        if site and (prefix == site or prefix.endswith("." + site)):
            return True
    return False


def fp8_skinny_hbm_pin_selected(prefix: str) -> bool:
    """TPU_FP8_SKINNY_HBM_PIN_SITES lists `prefix`'s site, "."-bounded: the layer's
    fp8_skinny weight operand is constrained to HBM."""
    if not prefix:
        return False
    for site in envs.TPU_FP8_SKINNY_HBM_PIN_SITES.split(","):
        site = site.strip()
        if site and (prefix == site or prefix.endswith("." + site)):
            return True
    return False


def _fp8_pallas_sched_group(prefix: str) -> int | None:
    """TPU_IDX_TOPK_SCHED_GROUPS: G2 for the q_b_proj of a DCP indexer layer (its
    indexer op, built at model init, registered the layer), else None."""
    if not envs.TPU_IDX_TOPK_SCHED_GROUPS or not prefix.endswith(".q_b_proj"):
        return None
    return streamidx_config.registered_layer_scheduling_group(prefix)


def _set_fp8_pallas_copy(layer: torch.nn.Module) -> None:
    """(Re)build the kernel's zero-padded K-major copy of a flipped `[n_in, n_out]`
    weight whose width is not a lane multiple (q_a + kv_a: 2624 -> 2688), moving raw
    bytes so no fp8-specific pad support is needed on the device. The original
    weight stays for the M > 16 XLA path, which is fast only on its own layout
    (fp8-gemm probe 05: +14% / +78% at M=4096 on the padded N- / K-major forms)."""
    weight = cast(torch.Tensor, layer.weight).data
    scale = cast(torch.Tensor, layer.weight_scale).data
    n_in, n_out = weight.shape
    n_pad = padded_n(n_out)
    raw = torch.zeros(n_in, n_pad, dtype=torch.uint8, device=weight.device)
    raw[:, :n_out].copy_(weight.contiguous().view(torch.uint8))
    pad_scale = torch.ones(n_pad, dtype=scale.dtype, device=scale.device)
    pad_scale[:n_out].copy_(scale)
    for name, t in (
        (FP8_PALLAS_WEIGHT, raw.view(weight.dtype)),
        (FP8_PALLAS_SCALE, pad_scale),
    ):
        if hasattr(layer, name):
            replace_parameter(layer, name, torch.nn.Parameter(t, requires_grad=False))
        else:
            layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))


@register_weight_loader_v2_supported_method
class VllmFp8LinearMethodTPU(Fp8LinearMethod):
    """
    TPU FP8 linear method that keeps weights in FP8 at runtime and quantizes
    activations dynamically inside a Pallas matmul bridge, unless
    TPU_FP8_LINEAR_W8A16_MAX_ROWS is opted in for small token buckets.

    Reuses vLLM's Fp8LinearMethod.create_weights() for correct FP8 weight and
    scale parameter allocation (needed by the weight loader). After loading,
    checkpoint FP8 weights are converted to the runtime FP8 layout and applied
    through `quantized_matmul`.

    Inherits from Fp8LinearMethod but skips GPU-specific __init__. Only
    sets attributes needed by create_weights().
    """

    def __init__(
        self,
        quant_config: Fp8Config,
        linear_config: VllmQuantLinearConfig | None = None,
        prefix: str = "",
    ):
        # Skip Fp8LinearMethod.__init__ which has GPU-specific code
        # (CUDA capability, Marlin, cutlass, W8A8BlockFp8LinearOp).
        # Set only the attributes that create_weights() reads.
        self.prefix = prefix
        self.online_fp8 = False
        self.online_fp8_policy: OnlineFp8Policy | None = None
        self.quant_config = quant_config
        self.weight_block_size = quant_config.weight_block_size
        self.block_quant = self.weight_block_size is not None
        self.act_q_static = quant_config.activation_scheme == "static"
        # These are needed by create_weights but are GPU-specific.
        # Set safe defaults so the parent's create_weights doesn't crash.
        self.use_marlin = False
        self.use_deep_gemm = False
        self.cutlass_block_fp8_supported = False
        self.is_scale_e8m0 = getattr(quant_config, "is_scale_e8m0", False)
        # vLLM types these as QuantKey for its GPU kernels; TPU leaves them unset.
        # pyrefly: ignore[bad-assignment]
        self.activation_quant_key = None
        # pyrefly: ignore[bad-assignment]
        self.weight_quant_key = None
        self.input_dtype = torch.get_default_dtype()
        self.out_dtype = torch.get_default_dtype()
        vllm_fp8.init_fp8_linear_kernel = lambda *args, **kwargs: None
        self.linear_config = linear_config
        self.w8a16_max_rows = (
            linear_config.w8a16_max_rows
            if linear_config is not None
            else envs.TPU_FP8_LINEAR_W8A16_MAX_ROWS
        )

        if quant_config.is_checkpoint_fp8_serialized:
            self._linear_quant_config = _get_linear_quant_config(self.linear_config)
        else:
            # Load-time quantization has its own fixed per-channel contract.
            self._linear_quant_config = (
                "float8_e4m3fn",
                torch.float8_e4m3fn,
                None,
                False,
            )

    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        **extra_weight_attrs,
    ):
        if self.online_fp8:
            # Define the per-layer state before the post-load hook can run.
            layer._tpu_online_fp8_processed = False
        if self.quant_config.is_checkpoint_fp8_serialized:
            orig_weight_block_size = self.weight_block_size
            refine_n = 1
            refine_k = 1
            if (
                self.block_quant
                and isinstance(orig_weight_block_size, (list, tuple))
                and len(orig_weight_block_size) == 2
            ):
                block_n, block_k = orig_weight_block_size
                eff_block_n = gcd(block_n, *output_partition_sizes)
                eff_block_k = gcd(block_k, input_size_per_partition)
                raw_output_sizes = getattr(layer, "output_sizes", None)
                full_output_sizes = (
                    raw_output_sizes
                    if isinstance(raw_output_sizes, (list, tuple))
                    else [output_size]
                )
                can_refine_n = all(s % block_n == 0 for s in full_output_sizes) and (
                    output_size > sum(output_partition_sizes)
                    or len(output_partition_sizes) > 1
                )
                can_refine_k = (
                    input_size % block_k == 0 and input_size > input_size_per_partition
                )
                if not can_refine_n:
                    eff_block_n = block_n
                if not can_refine_k:
                    eff_block_k = block_k
                refine_n = block_n // eff_block_n
                refine_k = block_k // eff_block_k
                self.weight_block_size = [eff_block_n, eff_block_k]
            try:
                Fp8LinearMethod.create_weights(
                    self,
                    layer,
                    input_size_per_partition,
                    output_partition_sizes,
                    input_size,
                    output_size,
                    params_dtype,
                    **extra_weight_attrs,
                )
            finally:
                self.weight_block_size = orig_weight_block_size
            if getattr(self.quant_config, "is_channel_quant", False) or getattr(
                self, "is_channel_quant", False
            ):
                weight_loader = extra_weight_attrs.get(
                    "weight_loader", getattr(layer, "weight_loader", None)
                )
                scale = ChannelQuantScaleParameterTPU(
                    data=torch.empty(
                        (sum(output_partition_sizes), 1), dtype=torch.float32
                    ),
                    output_dim=0,
                    weight_loader=weight_loader,
                )
                scale[:] = torch.finfo(torch.float32).min
                layer.register_parameter("weight_scale", scale)
            if hasattr(layer, "weight_scale_inv"):
                scale_inv = layer.weight_scale_inv
                if isinstance(scale_inv, torch.nn.Parameter):
                    raw_loader = getattr(
                        scale_inv,
                        "weight_loader",
                        getattr(layer, "weight_loader", None),
                    )
                    wrapped_loader = (
                        _wrap_block_scale_weight_loader(raw_loader)
                        if raw_loader is not None and (refine_n > 1 or refine_k > 1)
                        else raw_loader
                    )
                    scale_inv_tpu = BlockQuantScaleParameterTPU(
                        data=scale_inv.data,
                        input_dim=getattr(scale_inv, "input_dim", 1),
                        output_dim=getattr(scale_inv, "output_dim", 0),
                        weight_loader=wrapped_loader,
                        refine_n=refine_n,
                        refine_k=refine_k,
                    )
                    layer.register_parameter("weight_scale_inv", scale_inv_tpu)
                    if not hasattr(layer, "weight_scale"):
                        weight_scale = BlockQuantScaleParameterTPU(
                            data=scale_inv_tpu.data,
                            input_dim=scale_inv_tpu.input_dim,
                            output_dim=scale_inv_tpu.output_dim,
                            weight_loader=wrapped_loader,
                            refine_n=refine_n,
                            refine_k=refine_k,
                        )
                        layer.register_parameter("weight_scale", weight_scale)
            for param in [
                getattr(layer, "weight", None),
                getattr(layer, "weight_scale_inv", None),
                getattr(layer, "weight_scale", None),
            ]:
                if (
                    param is not None
                    and getattr(param, "weight_loader", None) is None
                    and hasattr(layer, "weight_loader")
                ):
                    param.weight_loader = layer.weight_loader
        else:
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod

            UnquantizedLinearMethod().create_weights(
                layer,
                input_size_per_partition,
                output_partition_sizes,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Convert dense linear checkpoint weights to runtime FP8."""
        layer = cast("TpuLinear", layer)
        if self.online_fp8:
            if layer._tpu_online_fp8_processed:
                return
            if layer.weight.dtype != torch.bfloat16:
                raise ValueError(
                    f"Online FP8 requires BF16 checkpoint weights: "
                    f"{self.prefix} has {layer.weight.dtype}"
                )
        if self.quant_config.is_checkpoint_fp8_serialized:
            raw_layer_block = getattr(layer, "weight_block_size", None)
            layer_block_size = (
                raw_layer_block
                if isinstance(raw_layer_block, (list, tuple))
                else self.weight_block_size
            )
            weight, weight_scale, requant_dtype_name, requant_block_size = (
                _process_fp8_linear_weights(
                    layer,
                    block_quant=self.block_quant,
                    weight_block_size=cast("tuple[int, int]", tuple(layer_block_size))
                    if layer_block_size is not None
                    else None,
                    linear_config=self.linear_config,
                    linear_quant_config=self._linear_quant_config,
                )
            )
        elif self.online_fp8:
            assert self.online_fp8_policy is not None
            weight, weight_scale, requant_block_size = quantize_online_fp8(
                layer.weight.data, self.online_fp8_policy
            )
            requant_dtype_name = "fp8"
        else:
            # Respect configured TPU quantization settings
            # (dtype, block size, kernel flags) on load.
            linear_quant_config = getattr(self, "_linear_quant_config", None)
            if linear_quant_config is None:
                linear_quant_config = _get_linear_quant_config(self.linear_config)
            desired_quant_dtype, requant_dtype, requant_block_size, blockwise_kernel = (
                linear_quant_config
            )
            if (
                requant_block_size is not None
                and isinstance(layer.weight, torch.Tensor)
                and layer.weight.shape[-1] < requant_block_size
            ):
                requant_block_size = None
                blockwise_kernel = False
            weight, weight_scale = quantize_tensor(
                layer.weight.data.to(torch.float32),
                quant_dtype=requant_dtype,
                axis=-1,
                block_size=requant_block_size,
            )
            weight_scale = _format_linear_scale_for_runtime(
                weight_scale,
                blockwise_kernel=blockwise_kernel,
            )
            requant_dtype_name = desired_quant_dtype

        # Canonical (k, n) layout: the runtime matmul is (m, k) @ (k, n), so
        # the checkpoint's [n_out, n_in] weight is transposed once here at load
        # instead of being transposed per step inside the contraction. Placed
        # where both branches above converge (fp8-serialized checkpoint and
        # load-time quantization) so neither can reach the matmul N-major, and
        # after quantization so the requantizer still sees the contracting dim
        # last (axis=-1). The reallocation below materializes the view.
        ckpt_n_out, ckpt_n_in = weight.shape
        # Layers whose weight is read raw by code expecting vLLM's
        # [n_out, n_in] keep that layout; `apply` below contracts accordingly.
        if getattr(layer, WEIGHT_FLIPPED_ATTR, False):
            if hasattr(layer, FP8_PALLAS_WEIGHT):
                _set_fp8_pallas_copy(layer)  # keep the kernel copy in step on reload
            return  # already flipped; reload paths re-enter this hook
        # Prevent transposing for embedding lookup, keep [vocab_size, hidden_size].
        is_embedding = isinstance(layer, VocabParallelEmbedding) and not isinstance(
            layer, ParallelLMHead
        )
        keep_vllm_layout = getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False) or is_embedding
        if not keep_vllm_layout:
            weight = weight.transpose(0, 1)

        # The dequant/requant chain may leave views backed by buffers of a
        # different shape (e.g. a squeezed [n_out, 1] scale). Give the
        # persistent parameters buffers of their own shape so the matmul
        # boundary needs no per-step `tt_jit_as_strided` program.
        weight = fresh_buffer(weight)
        weight_scale = fresh_buffer(weight_scale)

        replace_parameter(
            layer, "weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        if not keep_vllm_layout:
            setattr(layer, WEIGHT_FLIPPED_ATTR, True)
        if hasattr(layer, "weight_scale_inv"):
            delattr(layer, "weight_scale_inv")
        replace_parameter(layer, "weight_scale", weight_scale)

        # TPU_FP8_LINEAR_PALLAS: decode rows of a selected per-channel FP8 layer go to
        # the weight-streaming kernel (kernels/quantized_matmul/fp8_skinny.py).
        if (
            not keep_vllm_layout
            and weight_scale.ndim == 1
            and weight_scale.shape[0] == ckpt_n_out  # per output channel
            and weight.dtype == torch.float8_e4m3fn
            and (ckpt_n_in, padded_n(ckpt_n_out)) in TUNED  # measured shapes only
            and _fp8_linear_pallas_selected(getattr(layer, "prefix", "") or self.prefix)
        ):
            setattr(layer, FP8_PALLAS_N_ATTR, ckpt_n_out)
            padded_copy = padded_n(ckpt_n_out) != ckpt_n_out
            if padded_copy:
                _set_fp8_pallas_copy(layer)
            sched_group = _fp8_pallas_sched_group(
                getattr(layer, "prefix", "") or self.prefix
            )
            if sched_group is not None:
                setattr(layer, FP8_PALLAS_SCHED_GROUP_ATTR, sched_group)
            hbm_pin = fp8_skinny_hbm_pin_selected(
                getattr(layer, "prefix", "") or self.prefix
            )
            if hbm_pin:
                setattr(layer, FP8_PALLAS_HBM_PIN_ATTR, True)
            get_fp8_linear_pallas_op(
                padded_copy, sched_group, hbm_pin
            )  # build now: Dynamo cannot trace its Lock
        # Derive weight_block_size explicitly from weight_scale layout when
        # requant_block_size is unspecified.
        # Setting (1, weight.shape[1]) vs (weight.shape[0], 1) guarantees downstream
        # linear kernels and dequantization pipelines properly recognize scale broadcast
        # granularity right across tensor-parallel shards.
        if requant_block_size is None:
            # Stated in checkpoint [n_out, n_in] terms, which is what the
            # downstream dequantization pipelines read; the transpose above
            # changes only the runtime matmul layout, not scale granularity.
            if weight_scale.ndim == 1:
                if weight_scale.shape[0] == ckpt_n_out:
                    layer.weight_block_size = (1, ckpt_n_in)
                else:
                    layer.weight_block_size = (ckpt_n_out, 1)
            else:
                layer.weight_block_size = (ckpt_n_out, ckpt_n_in)
        else:
            layer.weight_block_size = requant_block_size

        if layer.weight.device.type == "tpu":
            synchronize_tensors(
                [layer.weight, layer.weight_scale]
                + [
                    getattr(layer, n)
                    for n in (FP8_PALLAS_WEIGHT, FP8_PALLAS_SCALE)
                    if hasattr(layer, n)
                ]
            )

        if self.online_fp8:
            layer._tpu_online_fp8_processed = True

        scale_desc = (
            "per-channel" if requant_block_size is None else str(requant_block_size)
        )
        logger.info_once(
            "FP8 linear weights requantized for runtime: "
            f"shape={list(layer.weight.shape)}, "
            f"weight_dtype={requant_dtype_name}, "
            f"scale={list(layer.weight_scale.shape)}, "
            f"requant_block_size={scale_desc}"
        )

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        layer = cast("TpuLinear", layer)
        weight = layer.weight
        if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
            # Stored [n_out, n_in] for a raw consumer; `quantized_matmul`
            # takes the canonical (k, n), so flip the view for the contraction.
            weight = weight.transpose(0, 1)
        slot = getattr(layer, _PREQUANT_ATTR, None)
        prequant = None if slot is None else slot.value
        if isinstance(layer, VocabParallelEmbedding):
            # Prevent the quantization of activations to FP8 (W8A16).
            out = torch.matmul(x, weight.to(x.dtype)) * layer.weight_scale.to(x.dtype)
        elif prequant is not None:
            # TPU_FUSED_ADD_RMSNORM_QUANT: the norm that produced `x` also
            # emitted its per-row fp8 quant (bit-identical to the one below).
            assert slot is not None
            slot.value = None
            x_q, x_scale = prequant
            out = prequantized_matmul(x_q, x_scale, weight, layer.weight_scale)
            out = out.reshape(*x.shape[:-1], out.shape[-1])
        elif getattr(layer, FP8_PALLAS_N_ATTR, None) is not None:
            # Only a DCP indexer layer's q_b_proj under TPU_IDX_TOPK_SCHED_GROUPS
            # carries a group; every other call is unchanged.
            sched_group = getattr(layer, FP8_PALLAS_SCHED_GROUP_ATTR, None)
            sched_kwargs = (
                {} if sched_group is None else {"scheduling_group_id": sched_group}
            )
            if getattr(layer, FP8_PALLAS_HBM_PIN_ATTR, False):
                sched_kwargs["hbm_pin"] = True
            out = quantized_matmul_pallas(
                x,
                weight,
                layer.weight_scale,
                getattr(layer, FP8_PALLAS_WEIGHT, None),
                getattr(layer, FP8_PALLAS_SCALE, None),
                **sched_kwargs,
            )
        else:
            fence = getattr(layer, ATTN_OUT_FENCE_OP_ATTR, None)
            if fence is not None:
                x = fence(x)
            out = quantized_matmul(
                x,
                weight,
                layer.weight_scale,
                w8a16_max_rows=self.w8a16_max_rows,
            )
        if bias is not None:
            out = out + bias
        return out

    def validate_prequantized_config(self, layer: LinearBase) -> None:
        """Raises at layer init unless `layer` supports pre-quantized W8A8 FP8."""
        # Static activation scales are ignored at runtime, matching `apply()`.
        if self.w8a16_max_rows:
            raise NotImplementedError(
                f"{layer.prefix}: pre-quantized FP8 matmul requires "
                f"w8a16_max_rows=0, got {self.w8a16_max_rows}"
            )
        if self.online_fp8:
            policy = self.online_fp8_policy
            if policy is not None and policy.weight_scheme == "per_block":
                raise NotImplementedError(
                    f"{layer.prefix}: pre-quantized FP8 matmul requires "
                    "per-channel or per-tensor online FP8, got "
                    f"weight_scheme={policy.weight_scheme!r}"
                )
        else:
            desired_dtype, requant_dtype, requant_block_size, blockwise_kernel = (
                self._linear_quant_config
            )
            if requant_dtype != torch.float8_e4m3fn:
                raise NotImplementedError(
                    f"{layer.prefix}: pre-quantized FP8 matmul requires "
                    "float8_e4m3fn runtime weights, got "
                    f"REQUANTIZE_WEIGHT_DTYPE={desired_dtype!r}"
                )
            if requant_block_size is not None or blockwise_kernel:
                raise NotImplementedError(
                    f"{layer.prefix}: pre-quantized FP8 matmul requires "
                    "per-channel XLA matmul (REQUANTIZE_BLOCK_SIZE=None, "
                    "ENABLE_QUANTIZED_MATMUL_KERNEL=0), got "
                    f"requant_block_size={requant_block_size}, "
                    f"enable_quantized_matmul_kernel={blockwise_kernel}"
                )
        if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False) or isinstance(
            layer, VocabParallelEmbedding
        ):
            raise NotImplementedError(
                f"{layer.prefix}: pre-quantized FP8 matmul requires canonical "
                "(k, n) runtime weight layout"
            )
        bias = layer.bias
        if bias is not None:
            bias_desc = (
                f"shape {tuple(bias.shape)}"
                if isinstance(bias, torch.Tensor)
                else type(bias).__name__
            )
            raise NotImplementedError(
                f"{layer.prefix}: pre-quantized FP8 matmul requires bias=None, "
                f"got bias {bias_desc}"
            )

    def apply_prequantized(
        self, layer: LinearBase, x_q: torch.Tensor, x_scale: torch.Tensor
    ) -> torch.Tensor:
        """Applies `layer`'s per-channel FP8 matmul to pre-quantized activations."""
        tpu_layer = cast("TpuLinear", layer)
        if not getattr(layer, WEIGHT_FLIPPED_ATTR, False):
            raise NotImplementedError(
                f"{layer.prefix}: pre-quantized FP8 matmul requires transposed "
                f"(k, n) weights ({WEIGHT_FLIPPED_ATTR}=False)"
            )
        if tpu_layer.weight.dtype != torch.float8_e4m3fn:
            raise NotImplementedError(
                f"{layer.prefix}: pre-quantized FP8 matmul requires "
                f"float8_e4m3fn weights, got {tpu_layer.weight.dtype}"
            )
        if tpu_layer.weight_scale.ndim != 1:
            raise NotImplementedError(
                f"{layer.prefix}: pre-quantized FP8 matmul requires 1-D "
                f"per-channel weight_scale, got shape "
                f"{tuple(tpu_layer.weight_scale.shape)}"
            )
        return fp8_linear_op.prequantized_fp8_matmul(
            x_q, x_scale, tpu_layer.weight, tpu_layer.weight_scale
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        layer = cast("TpuLinear", layer)
        flat = input_.reshape(-1)
        out_dtype = getattr(layer, "params_dtype", None) or torch.get_default_dtype()
        w = torch.index_select(layer.weight, 0, flat).to(out_dtype)
        s = torch.index_select(layer.weight_scale, 0, flat).to(out_dtype).unsqueeze(-1)
        return (w * s).reshape(*input_.shape, -1)

    def tie_weights(self, layer: torch.nn.Module, embed_tokens: torch.nn.Module):
        layer.weight = embed_tokens.weight
        layer.weight_scale = embed_tokens.weight_scale
        setattr(layer, KEEP_VLLM_LAYOUT_ATTR, True)
        return layer


def _only_child(module: torch.nn.Module, cls: type) -> torch.nn.Module | None:
    """Return the direct child of type `cls` when there is exactly one."""
    found = [child for child in module.children() if isinstance(child, cls)]
    return found[0] if len(found) == 1 else None


# Measured on TPU7x (kernel + serving) and v6e (prefill/decode kernel bench).
_FENCED_ATTN_OUT_CHIPS = frozenset(
    {pltpu.ChipVersion.TPU_7X, pltpu.ChipVersion.TPU_V6E}
)


def tag_attn_out_relayout_projections(model: torch.nn.Module) -> int:
    """Tag the FP8 `o_proj` layers that read an attention-output relayout.

    A module that directly owns exactly one `Attention` and exactly one
    `RowParallelLinear` is an attention block, and that linear is its output
    projection. The layers are matched by type, so a renamed attribute cannot
    hide them. Only measured on TPU7x and v6e, so other chips are left untagged.

    Returns the number of tagged layers.
    """
    tagged = 0
    for module in model.modules():
        attn = _only_child(module, Attention)
        o_proj = _only_child(module, RowParallelLinear)
        if attn is None or o_proj is None:
            continue
        if hasattr(o_proj, ATTN_OUT_FENCE_OP_ATTR):
            delattr(o_proj, ATTN_OUT_FENCE_OP_ATTR)
        if (
            not isinstance(o_proj.quant_method, VllmFp8LinearMethodTPU)
            or not isinstance(o_proj.weight, torch.Tensor)
            or not o_proj.weight.dtype.is_floating_point
        ):
            continue
        if get_chip_version() not in _FENCED_ATTN_OUT_CHIPS:
            continue
        # Extra query-side heads carry an output gate that is multiplied into
        # the attention output before `o_proj`. XLA fuses that multiply into
        # the quantization and leaves no `f32` relayout to remove, so a fence
        # there only adds a pass that writes the gated `bf16` tensor to HBM.
        qkv_proj = _only_child(module, QKVParallelLinear)
        if qkv_proj is not None and qkv_proj.num_heads != attn.num_heads:
            continue
        setattr(o_proj, ATTN_OUT_FENCE_OP_ATTR, optimization_barrier_op())
        tagged += 1
    return tagged


def resolve_online_fp8(
    config: VllmQuantConfig,
    layer: torch.nn.Module,
    prefix: str,
    base_method: QuantizeMethodBase | None,
) -> QuantizeMethodBase | None:
    policy = config.online_fp8_policy
    if policy is None:
        return base_method
    selected, aliases = policy.select(prefix, config.packed_modules_mapping)
    if not selected:
        return base_method
    if not isinstance(layer, LinearBase):
        raise ValueError(f"Online FP8 target is not a supported Linear: {prefix}")
    if not isinstance(base_method, UnquantizedLinearMethod):
        if (
            isinstance(base_method, VllmFp8LinearMethodTPU)
            and not base_method.quant_config.is_checkpoint_fp8_serialized
            and should_quantize_on_load(prefix)
        ):
            raise ValueError(
                f"Online FP8 target {prefix} is already quantized on load by "
                "QUANTIZE_ON_LOAD_PREFIXES; select it with only one of the two"
            )
        raise ValueError(
            f"Online FP8 target {prefix} already has checkpoint "
            f"method {type(base_method).__name__}"
        )
    online_config = VllmFp8Config(
        is_checkpoint_fp8_serialized=False,
        activation_scheme="dynamic",
        weight_block_size=None,
    )
    method = VllmFp8LinearMethodTPU(online_config, prefix=prefix)
    method.online_fp8 = True
    method.online_fp8_policy = policy
    policy.selected[prefix] = aliases
    return method
