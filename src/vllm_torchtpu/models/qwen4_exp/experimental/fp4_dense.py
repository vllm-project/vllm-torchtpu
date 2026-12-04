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
from vllm_torchtpu.logger import init_logger

from . import envs
from .fp4pc import quant_kn

logger = init_logger(__name__)

# Decode-step linears outside the megakernel (module path suffixes). in_proj_ba
# (12 output columns per rank) stays BF16: below one lane tile, ~60 KB a layer.
# attn_out_full / shared_expert_local are prefill-only sequence-parallel copies.
_LINEARS = re.compile(
    r"(linear_attn\.(in_proj_qkvz|in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|self_attn\.indexer\.index_qk_proj"
    r"|fc_embedding|fc_hidden"
    r"|ple\.(key_proj|value_proj))$"
)

_OPS: dict[bool, Any] = {}
FP4_W, FP4_S = "fp4_w", "fp4_s"


def _op(nk: bool):
    op = _OPS.get(nk)
    if op is None:
        from torch_tpu._internal import pallas

        from .kernels.fp4_linear import make_core

        max_rows = envs.QWEN4_EXP_FP4_DENSE_MAX_ROWS
        op = pallas.jax_op(
            f"qwen4_exp::fp4_linear_w4a16_{'nk' if nk else 'kn'}_r{max_rows}_v1",
            make_core(nk, max_rows),
        )

        @op.register_fake
        def fake(x, w, q, s):
            return x.new_empty((*x.shape[:-1], 2 * q.shape[-1]), dtype=x.dtype)

        _OPS[nk] = op
    return op


def fp4_linear(
    x: torch.Tensor, w: torch.Tensor, q: torch.Tensor, s: torch.Tensor, nk: bool
) -> torch.Tensor:
    """`x` bf16 `[..., K]` times the layer weight: FP4 (`q` float4_e2m1fn_x2
    `[K, N // 2]`, `s` f32 `[N]`) for calls of <= QWEN4_EXP_FP4_DENSE_MAX_ROWS
    rows, else the BF16 `w` (`[N, K]` when `nk`, else `[K, N]`)."""
    return _op(nk)(x, w, q, s)


def _kmajor(layer: torch.nn.Module) -> tuple[torch.Tensor, bool] | None:
    """(the layer's weight as `[K, N]`, whether it is stored `[N, K]`), or None."""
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
    return (w.data, False) if flipped else (w.data.t(), True)


def _wrap_quant_method(layer: torch.nn.Module) -> None:
    qm = layer.quant_method
    cls = type(qm)
    if getattr(cls, "_fp4_dense", False):
        return

    def apply(self, layer, x, bias=None):
        if bias is None and getattr(layer, FP4_W, None) is not None:
            return fp4_linear(
                x, layer.weight, getattr(layer, FP4_W), getattr(layer, FP4_S),
                layer._fp4_nk,
            )
        return cls.apply(self, layer, x, bias)

    sub = type(f"Fp4Dense{cls.__name__}", (cls,), {"apply": apply, "_fp4_dense": True})
    qm.__class__ = sub


def arm_linear(layer: torch.nn.Module, name: str) -> bool:
    got = _kmajor(layer)
    if got is None:
        logger.warning("QWEN4_EXP_FP4_DENSE: %s not a 2-D BF16 dense weight; kept", name)
        return False
    w, nk = got
    k, n = (int(d) for d in w.shape)
    if n % 128 or k % 64:
        logger.warning("QWEN4_EXP_FP4_DENSE: %s [K %d, N %d] off-tile; kept BF16", name, k, n)
        return False
    q, s = quant_kn(w)
    layer.register_buffer(FP4_W, q, persistent=False)
    layer.register_buffer(FP4_S, s, persistent=False)
    layer._fp4_nk = nk
    _wrap_quant_method(layer)
    _op(nk)  # build the jax op now: building it inside the dynamo trace fails
    return True


def quant_rows(w_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`[N, K]` weight -> (float4_e2m1fn_x2 `[N, K // 2]` packed along K, f32 `[N]`):
    the per-output-channel format for kernels that read the weight `[N, K]`."""
    from vllm_torchtpu.megakernel.adapter.expert_views import fp4mk_native

    from .fp4pc import codes

    f = w_nk.float()
    sc = f.abs().amax(dim=1) / 6.0
    inv = torch.where(sc == 0, torch.zeros_like(sc), 1.0 / sc)
    c = codes(f * inv[:, None])
    return fp4mk_native(c[:, 0::2] + c[:, 1::2] * 16), sc


def arm_group_weight(attn: torch.nn.Module) -> bool:
    """QSA's DCP-merge `o_proj_group_weight` (`[H, G * D]`, read by F.linear)."""
    w = getattr(attn, "o_proj_group_weight", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16:
        return False
    q, s = quant_kn(w.data.t())
    attn.register_buffer("fp4_group_w", q, persistent=False)
    attn.register_buffer("fp4_group_s", s, persistent=False)
    _op(True)  # attention passes o_proj_group_weight [N, K] (see _op in arm_linear)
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
        if hasattr(module, "arm_fp4") and hasattr(module, "input_mix_weight_down"):
            if module.arm_fp4():
                armed += 1
                bytes_fp4 += module.fp4_down.numel() + module.fp4_up.numel()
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
