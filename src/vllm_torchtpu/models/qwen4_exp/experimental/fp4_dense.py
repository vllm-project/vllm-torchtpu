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
"""FP4 dense linears of the Qwen3.8 decode step outside the megakernel.

Under QWEN4_EXP_FP4_DENSE, `arm_model` quantizes each listed linear's loaded BF16
weight once (fp4pc.quant_kn, K-major, per-output-channel f32 scale) and gives the
layer a quant method whose `apply` runs the W4A16 Pallas kernel
(kernels/fp4_linear.py) for calls of at most QWEN4_EXP_FP4_DENSE_MAX_ROWS rows.
Larger calls (prefill chunks) and every raw reader of `layer.weight` keep the
BF16 weight, which the FP4 checkpoint loads as the dequantized FP4 values.
Activations stay BF16. Env unset: nothing is armed and programs are unchanged.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from vllm.logger import init_logger

from . import envs
from .fp4pc import quant_kn

logger = init_logger(__name__)

# Decode-step linears outside the megakernel (module path suffixes). in_proj_ba
# (12 output columns per rank) stays BF16: below one lane tile, ~60 KB a layer.
# attn_out_full / shared_expert_local are prefill-only sequence-parallel copies.
_LINEARS = re.compile(
    r"(linear_attn\.(in_proj_qkvz|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|self_attn\.indexer\.index_qk_proj"
    r"|fc_embedding|fc_hidden"
    r"|ple\.(key_proj|value_proj))$"
)

_OP: Any = None
FP4_W, FP4_S = "fp4_w", "fp4_s"


def _op():
    global _OP
    if _OP is None:
        from torch_tpu._internal import pallas

        from .kernels.fp4_linear import fp4_linear_jax

        op = pallas.jax_op("qwen4_exp::fp4_linear_w4a16_v1", fp4_linear_jax)

        @op.register_fake
        def fake(x, w, s):
            return x.new_empty((*x.shape[:-1], 2 * w.shape[-1]), dtype=x.dtype)

        _OP = op
    return _OP


def fp4_linear(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """`x` bf16 `[..., K]` @ (`w` float4_e2m1fn_x2 `[K, N // 2]` * `s` f32 `[N]`)."""
    return _op()(x, w, s)


def rows_ok(x: torch.Tensor) -> bool:
    """Whether a call of `x`'s rows is decode-sized (QWEN4_EXP_FP4_DENSE_MAX_ROWS)."""
    rows = x.numel() // max(int(x.shape[-1]), 1)
    return rows <= envs.QWEN4_EXP_FP4_DENSE_MAX_ROWS


def use_fp4(x: torch.Tensor, owner: Any) -> bool:
    """Whether a call of `x`'s rows on `owner` (armed) takes the FP4 kernel."""
    return getattr(owner, FP4_W, None) is not None and rows_ok(x)


def _kmajor(layer: torch.nn.Module) -> torch.Tensor | None:
    """The layer's weight as `[K, N]` (K = in_features), or None if not 2-D dense."""
    w = getattr(layer, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16:
        return None
    from vllm_torchtpu.layers.adapter.quantization.unquantized import (
        VllmUnquantizedLinearMethod,
    )
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR

    flipped = isinstance(
        getattr(layer, "quant_method", None), VllmUnquantizedLinearMethod
    ) and getattr(layer, WEIGHT_FLIPPED_ATTR, False)
    return w.data if flipped else w.data.t()


def _wrap_quant_method(layer: torch.nn.Module) -> None:
    qm = layer.quant_method
    cls = type(qm)
    if getattr(cls, "_fp4_dense", False):
        return

    def apply(self, layer, x, bias=None):
        if bias is None and use_fp4(x, layer):
            return fp4_linear(x, getattr(layer, FP4_W), getattr(layer, FP4_S))
        return cls.apply(self, layer, x, bias)

    sub = type(f"Fp4Dense{cls.__name__}", (cls,), {"apply": apply, "_fp4_dense": True})
    qm.__class__ = sub


def arm_linear(layer: torch.nn.Module, name: str) -> bool:
    w = _kmajor(layer)
    if w is None:
        logger.warning("QWEN4_EXP_FP4_DENSE: %s not a 2-D BF16 dense weight; kept", name)
        return False
    k, n = (int(d) for d in w.shape)
    if n % 128 or k % 64:
        logger.warning("QWEN4_EXP_FP4_DENSE: %s [K %d, N %d] off-tile; kept BF16", name, k, n)
        return False
    q, s = quant_kn(w)
    setattr(layer, FP4_W, q)
    setattr(layer, FP4_S, s)
    _wrap_quant_method(layer)
    return True


def arm_group_weight(attn: torch.nn.Module) -> bool:
    """QSA's DCP-merge `o_proj_group_weight` (`[H, G * D]`, read by F.linear)."""
    w = getattr(attn, "o_proj_group_weight", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16:
        return False
    q, s = quant_kn(w.data.t())
    attn.fp4_group_w, attn.fp4_group_s = q, s
    return True


def arm_model(model: torch.nn.Module, what: str = "model") -> int:
    """Quantize every listed decode linear of `model` (target or draft) once;
    returns how many. Call after loading (weights in their final layout) and
    before the fused MoE decode arming."""
    if not envs.QWEN4_EXP_FP4_DENSE:
        return 0
    armed, kept, bytes_fp4 = 0, [], 0
    for name, module in model.named_modules():
        if _LINEARS.search(name) and hasattr(module, "quant_method"):
            if arm_linear(module, name):
                armed += 1
                bytes_fp4 += getattr(module, FP4_W).numel() + 4 * getattr(module, FP4_S).numel()
            else:
                kept.append(name)
        if hasattr(module, "o_proj_group_weight") and arm_group_weight(module):
            armed += 1
    logger.info(
        "QWEN4_EXP_FP4_DENSE engaged: %d dense linears of the %s quantized to FP4 "
        "(per-output-channel f32 scales, W4A16 at <= %d rows, %.1f MB); kept BF16: %s",
        armed,
        what,
        envs.QWEN4_EXP_FP4_DENSE_MAX_ROWS,
        bytes_fp4 / 1e6,
        kept or "none",
    )
    return armed
