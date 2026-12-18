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
"""The GDN gated norm with out_proj's fp8 quantization fused.

In a Qwen3.5 engine (``hooks.maybe_install_fused_gdn_norm_quant``),
:func:`install_after_loading` has vLLM's loader call
:func:`route_loaded_model` on every model it finishes, which calls
:func:`install_if_supported` where the Qwen3.5 rule turns the kernel on
(``hooks.fused_gdn_norm_quant``). :func:`install` checks every
gated-delta-net layer and sets the fused gated norm hook it inherits from
vLLM (``_fused_gdn_gated_rms_norm``) to :func:`fused_gdn_gated_rms_norm`:
one kernel produces out_proj's fp8 rows and scales from the GDN output and
the gate, and out_proj's fp8 linear contracts them with its weight, instead
of ``RMSNormGated`` followed by the fp8 linear quantizing the normed rows.
"""

import functools
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNormGated
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)

from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen3_5 import hooks, settings
from vllm_torchtpu.models.qwen3_5.kernels import gated_norm_quant as gnq

logger = init_logger(__name__)

# Steps of fewer rows run the JAX reference inside the same custom op.
MIN_ROWS = 16

# Marks the wrapper install_after_loading puts on the loader's post-processing.
_INSTALLED_ATTR = "_tpu_gdn_fused_norm_quant"

_norm_quant_ops: dict[float, Callable] = {}


def _build_ops(eps: float) -> None:
    """Register the gated norm + fp8 quantization op for one norm epsilon,
    and the fp8 linear's pre-quantized matmul op that consumes its rows.

    The op computes the gated norm and out_proj's per-token FP8 rows and
    scales in one kernel; registering ops inside a traced forward is not
    allowed, so :func:`install` builds them.
    """
    fp8_linear_op.register_fp8_linear_ops()
    if eps in _norm_quant_ops:
        return

    def gated_norm_quant(
        o: jax.Array, z: jax.Array, w_norm: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        if o.shape[0] < MIN_ROWS:
            q, s = gnq.reference(o, z, w_norm, eps)
        else:
            q, s = gnq.gated_norm_quant(o, z, w_norm, eps)
        # The fp8 bits as uint8, the form the fp8 linear's pre-quantized
        # matmul (fp8_linear_op.prequantized_fp8_matmul) takes.
        q = jax.lax.bitcast_convert_type(q.reshape(o.shape[0], -1), jnp.uint8)
        return q, s

    norm_quant_op = pallas.jax_op(
        f"pallas::gdn_gated_norm_quant_{len(_norm_quant_ops)}",
        gated_norm_quant,
    )

    def fake_norm_quant(o, z, w_norm):
        rows = o.shape[0]
        return (
            o.new_empty((rows, o.shape[1] * o.shape[2]), dtype=torch.uint8),
            o.new_empty((rows, 1), dtype=torch.float32),
        )

    norm_quant_op.register_fake(fake_norm_quant)
    _norm_quant_ops[eps] = norm_quant_op


def unsupported_reason(layer: QwenGatedDeltaNetAttention) -> str | None:
    """Why the fused path cannot serve ``layer``, or None."""
    norm, out_proj = layer.norm, layer.out_proj
    if not isinstance(norm, RMSNormGated):
        return f"the output norm is {type(norm).__name__}, not RMSNormGated"
    if not norm.norm_before_gate:
        return "the output norm gates before normalizing"
    if norm.activation not in ("swish", "silu"):
        return f"the output norm gates with {norm.activation}, not silu"
    if norm.group_size not in (None, norm.weight.shape[0]):
        return f"the output norm groups by {norm.group_size}, not per head"
    if out_proj.weight.dtype != torch.float8_e4m3fn:
        return f"out_proj weight is {out_proj.weight.dtype}, not float8_e4m3fn"
    weight_scale = cast(torch.Tensor, out_proj.weight_scale)
    if weight_scale.shape != (cast(torch.Tensor, out_proj.weight).shape[-1],):
        return (
            f"out_proj scale is {tuple(weight_scale.shape)}, not "
            "per-channel (set no REQUANTIZE_BLOCK_SIZE)"
        )
    if not getattr(out_proj, WEIGHT_FLIPPED_ATTR, False):
        return "out_proj weight is not in the (k, n) layout"
    if out_proj.bias is not None and not out_proj.skip_bias_add:
        return "out_proj has a bias"
    if not out_proj.input_is_parallel:
        return "out_proj input is not parallel"
    method = out_proj.quant_method
    if not isinstance(method, linear_common.PrequantLinearMethod):
        return (
            f"out_proj's method {type(method).__name__} cannot take pre-quantized rows"
        )
    if not method.serves_prequant_rows(out_proj):
        # The fused path always quantizes the rows (W8A8); keep the linear's
        # own small-step W8A16 when TPU_FP8_LINEAR_W8A16_MAX_ROWS opts into it.
        return (
            f"out_proj's method {type(method).__name__} does not serve "
            "pre-quantized rows (as when it runs small steps W8A16 under "
            "TPU_FP8_LINEAR_W8A16_MAX_ROWS)"
        )
    return None


def install(model: torch.nn.Module) -> int:
    """Route every GDN layer's output projection through the fused path.

    Call after the weights are processed. Refuses a model it cannot serve.
    """
    layers = [
        module
        for module in model.modules()
        if isinstance(module, QwenGatedDeltaNetAttention)
    ]
    if not layers:
        raise NotImplementedError(
            "The fused GDN gated norm + FP8 quantization needs gated-delta-net "
            "layers, and the model has no gated-delta-net layer."
        )
    for layer in layers:
        reason = unsupported_reason(layer)
        if reason is not None:
            raise NotImplementedError(
                f"The fused GDN gated norm + FP8 quantization cannot serve "
                f"{layer.prefix}: {reason}."
            )
    for layer in layers:
        _build_ops(float(layer.norm.eps))
        # The hook vLLM's GDN layer inherits (set by its __init__); the layer
        # runs out_proj on what it returns. torch's Module.__setattr__ stub
        # only accepts modules and tensors.
        # pyrefly: ignore[bad-argument-type]
        layer._fused_gdn_gated_rms_norm = fused_gdn_gated_rms_norm
    logger.info(
        "[GDN] %d layers run the gated norm and out_proj fp8 quantization "
        "as one kernel",
        len(layers),
    )
    return len(layers)


def install_if_supported(model: torch.nn.Module, strict: bool = False) -> int:
    """:func:`install` when every gated-delta-net layer can take the fused
    path; the number of layers routed.

    A model without GDN layers (a pipeline stage or a draft without them)
    keeps the ``RMSNormGated`` + linear path. So does a model with a layer the
    kernel cannot serve (for example a BF16 or block-scaled out_proj), with
    one log line; with ``strict`` (the setting asked for the kernel), such a
    layer raises instead.
    """
    layers = [
        module
        for module in model.modules()
        if isinstance(module, QwenGatedDeltaNetAttention)
    ]
    if not layers:
        return 0
    for layer in layers:
        reason = unsupported_reason(layer)
        if reason is not None and strict:
            raise NotImplementedError(
                f"additional_config[{settings.SECTION!r}]"
                f"['fused_gdn_norm_quant'] is true, but the fused GDN gated norm "
                f"+ FP8 quantization cannot serve {layer.prefix}: {reason}. Unset "
                "the setting to keep RMSNormGated and the FP8 linear."
            )
        if reason is not None:
            logger.info(
                "[GDN] Fused gated norm + FP8 quantization not used: %s: %s.",
                layer.prefix,
                reason,
            )
            return 0
    return install(model)


def route_loaded_model(model: torch.nn.Module) -> int:
    """Route the GDN output projections of a model vLLM's loader finished
    through the fused kernel when the engine config it is loaded under turns
    the kernel on (``hooks.fused_gdn_norm_quant``) and every GDN layer
    allows it. When the setting is explicitly true, a GDN layer the kernel
    cannot serve raises; a model without GDN layers is left alone either way.
    Returns the number of layers routed."""
    vllm_config = get_current_vllm_config()
    if not hooks.fused_gdn_norm_quant(vllm_config):
        return 0
    # An explicit true must not quietly keep the unfused path.
    explicit = settings.get(vllm_config).fused_gdn_norm_quant is True
    return install_if_supported(model, strict=explicit)


def install_after_loading() -> None:
    """Call :func:`route_loaded_model` on every model vLLM's loader builds,
    right after its weights are processed into their runtime layout (the
    out_proj's FP8 weight, scales and (k, n) layout the fused path checks).

    Idempotent. Every model a loader builds, pipeline stages and the draft
    included, passes through ``process_weights_after_loading``, so the
    routing needs no call of its own in the runner.
    """
    from vllm.model_executor.model_loader import base_loader

    original = base_loader.process_weights_after_loading
    if getattr(original, _INSTALLED_ATTR, False):
        return

    @functools.wraps(original)
    def process_weights_after_loading(model, model_config, target_device):
        result = original(model, model_config, target_device)
        route_loaded_model(model)
        return result

    setattr(process_weights_after_loading, _INSTALLED_ATTR, True)
    base_loader.process_weights_after_loading = process_weights_after_loading


def fused_gdn_gated_rms_norm(
    *,
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    **unused: object,
) -> QuantizedActivation:
    """vLLM's fused gated norm hook, called with upstream's arguments: x (the
    core attention output) and z, both [tokens, local value dim], and the
    norm's weight and eps.

    Returns out_proj's input pre-quantized: the normed rows as per-token fp8
    (their bits as uint8) with their f32 scales [tokens, 1]. out_proj's fp8
    linear contracts them with its weight (``apply_prequantized``) and
    out_proj all-reduces the result as for any input. The other arguments
    are not read: ``out`` is not written (the rows are new tensors), and
    :func:`install` already checked ``out_proj``, ``norm_before_gate`` and
    ``activation``.
    """
    del unused
    rows = x.shape[0]
    q, scale = _norm_quant_ops[float(eps)](
        x.view(rows, num_v_heads, head_v_dim), z, weight
    )
    return QuantizedActivation(
        data=q,
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kFp8DynamicTokenSym,
    )
