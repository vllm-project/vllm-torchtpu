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
"""Zero-copy routed-expert weight view helpers for `megakernel.adapter`."""

from __future__ import annotations

import logging
from typing import Any

import torch

from vllm_torchtpu.megakernel.core.dma import pool_alias
from vllm_torchtpu.megakernel.core.errors import MegakernelLayoutError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec

logger = logging.getLogger(__name__)


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise MegakernelLayoutError(msg)


def get_routed_experts(mlp: Any) -> Any:
    """Return the routed-experts module holding `w13_weight` / `w2_weight`."""
    experts = getattr(mlp, "experts", None)
    if experts is not None:
        routed = getattr(experts, "routed_experts", experts)
        if hasattr(routed, "w13_weight"):
            return routed
    if hasattr(mlp, "w13_weight"):
        return mlp
    raise MegakernelLayoutError(
        f"cannot locate routed experts (w13_weight/w2_weight) on {type(mlp).__name__}"
    )


FP4MK_ENGAGED = "megakernel FP4 decode experts engaged"
_F4X2 = getattr(torch, "float4_e2m1fn_x2", None)
_FP4MK_STATE = {"layers": 0}
_FP4MK_NATIVE_OP: Any = None


def _fp4mk_need_own(out: torch.Tensor, src: torch.Tensor, what: str) -> None:
    """Fail-closed own-buffer guard: `out` must not alias `src`'s storage."""
    _need(
        out.untyped_storage().data_ptr() != src.untyped_storage().data_ptr(),
        f"{what} shares its storage with its source (a view), want its own buffer",
    )
    _need(
        not out._is_view() and out.storage_offset() == 0 and out.is_contiguous(),
        f"{what} must be its own contiguous buffer (not a view, storage offset 0)",
    )


def fp4mk_native(q: torch.Tensor) -> torch.Tensor:
    """Return e2m1 codes `q` (`uint8 [EW, K, N // 2]`) as a `float4_e2m1fn_x2`
    tensor backed by its own contiguous buffer (avoiding `as_strided` view
    rematerialization on TPU)."""
    global _FP4MK_NATIVE_OP
    if q.device.type == "tpu":
        if _FP4MK_NATIVE_OP is None:
            from torch_tpu._internal import pallas

            from vllm_torchtpu.megakernel.adapter.fp4mk_native_op import (
                fp4mk_native_jax,
            )

            _FP4MK_NATIVE_OP = pallas.jax_op(
                "pallas::megakernel_fp4_native", fp4mk_native_jax
            )
        out = _FP4MK_NATIVE_OP(q)
    else:
        out = torch.empty(tuple(q.shape), dtype=_F4X2, device=q.device)
        out.view(torch.uint8).copy_(q)
    _need(
        out.dtype == _F4X2 and tuple(out.shape) == tuple(q.shape),
        f"fp4mk_native: got {out.dtype} {tuple(out.shape)}, "
        f"want {_F4X2} {tuple(q.shape)}",
    )
    _fp4mk_need_own(out, q, "fp4mk_native: the fp4 expert weight")
    _need(
        bool(torch.equal(out.view(torch.uint8), q)),
        "fp4mk_native: fp4 bytes differ from the e2m1 codes",
    )
    return out


def fp4mk_codes(y: torch.Tensor) -> torch.Tensor:
    """Round f32 `y` (already clipped to [-6, 6]) to e2m1 uint8 codes (RNE)."""
    a = y.abs()
    mag = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    return mag + torch.signbit(y).to(torch.uint8) * 8


def fp4mk_requant(
    w8: torch.Tensor, s8: torch.Tensor, chunk: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Requantize FP8 experts `[EW, K, N]` + per-channel scales -> packed uint8
    e2m1 codes `[EW, K, N // 2]` (low nibble = even index) and f32 scales `[EW, N]`."""
    ew, k, n = (int(d) for d in w8.shape)
    s = s8.reshape(ew, n).float()
    q_out = torch.empty((ew, k, n // 2), dtype=torch.uint8, device=w8.device)
    s_out = torch.empty((ew, n), dtype=torch.float32, device=w8.device)
    for e0 in range(0, ew, chunk):
        e1 = min(ew, e0 + chunk)
        f = w8[e0:e1].float() * s[e0:e1, None, :]
        scale = f.abs().amax(dim=1) / 6.0
        inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
        y = torch.clamp(f * inv[:, None, :], -6.0, 6.0)
        c = fp4mk_codes(y)
        q_out[e0:e1] = c[..., 0::2] + c[..., 1::2] * 16
        s_out[e0:e1] = scale
    return q_out, s_out


_CHANNEL_SCALE_2D_ATTRS = ("w13_channel_scale_2d", "w2_channel_scale_2d")


def _squeeze_channel_scale_2d(scale: Any) -> Any:
    s = getattr(scale, "data", scale)
    while s.ndim > 2 and s.shape[1] == 1:
        s = s.squeeze(1)
    return s


def _refresh_channel_scales_2d(experts: Any) -> None:
    """Keep cached `[E, N]` channel scales aligned after in-place FP4 requant."""
    if not any(
        getattr(experts, name, None) is not None for name in _CHANNEL_SCALE_2D_ATTRS
    ):
        return
    s13_raw = getattr(experts, "w13_weight_scale_inv", None)
    if s13_raw is None:
        s13_raw = getattr(experts, "w13_weight_scale", None)
    s2_raw = getattr(experts, "w2_weight_scale_inv", None)
    if s2_raw is None:
        s2_raw = getattr(experts, "w2_weight_scale", None)
    if s13_raw is None or s2_raw is None:
        return
    scales = [_squeeze_channel_scale_2d(s) for s in (s13_raw, s2_raw)]
    if any(s.ndim != 2 for s in scales):
        return
    from vllm_torchtpu.utils import fresh_buffer

    for name, s in zip(_CHANNEL_SCALE_2D_ATTRS, scales):
        s_buf = fresh_buffer(s)
        if callable(getattr(experts, "register_buffer", None)):
            experts.register_buffer(name, s_buf, persistent=False)
        else:
            setattr(experts, name, s_buf)


def _fp4mk_requant_experts(experts: Any) -> None:
    """In-place FP8 -> FP4 requantization of routed `w13`/`w2` and their scales.

    Idempotent: returns immediately after refreshing any cached 2D scales if
    `w13_weight` is already `float4_e2m1fn_x2`.
    """
    _need(
        _F4X2 is not None,
        "VLLM_TPU_FP4_DECODE_EXPERTS=1 needs torch.float4_e2m1fn_x2",
    )
    if experts.w13_weight.dtype == _F4X2:
        _refresh_channel_scales_2d(experts)
        return
    from vllm_torchtpu.utils import fresh_buffer

    shapes = []
    for name in ("w13", "w2"):
        w = getattr(experts, f"{name}_weight")
        s_name = f"{name}_weight_scale_inv"
        if getattr(experts, s_name, None) is None:
            s_name = f"{name}_weight_scale"
        s_raw = getattr(experts, s_name)
        q, s = fp4mk_requant(w.data, s_raw.data)
        shapes.append(f"{name} {tuple(w.shape)} -> {tuple(q.shape)}")
        setattr(
            experts,
            f"{name}_weight",
            torch.nn.Parameter(fp4mk_native(q), requires_grad=False),
        )
        if s.device.type == "tpu":
            from vllm_torchtpu.utils import fresh_buffer

            s_own = fresh_buffer(s.reshape(s_raw.shape))
        else:
            s_own = s.reshape(s_raw.shape).clone().contiguous()
        _fp4mk_need_own(s_own, s, s_name)
        _need(
            bool(torch.equal(s_own, s.reshape(s_raw.shape))),
            f"{s_name}: values differ after fresh_buffer",
        )
        setattr(experts, s_name, torch.nn.Parameter(s_own, requires_grad=False))
    _refresh_channel_scales_2d(experts)
    _FP4MK_STATE["layers"] += 1
    if _FP4MK_STATE["layers"] == 1:
        logger.info(
            "%s: first layer requantized FP8 -> FP4 e2m1 "
            "(float4_e2m1fn_x2, own buffers): %s",
            FP4MK_ENGAGED,
            "; ".join(shapes),
        )


def pack_expert_views_layer(
    mlp: Any,
    g: Any,
    ex: ExecSpec,
    tk_e13: int,
    tk_e2: int,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Extract per-layer routed expert weights (`e13`, `e2`) and scales (`es_mk`).

    FP4 experts (`torch.float4_e2m1fn_x2`, K-major, block-128 fp32 scales
    `[EW, K/128, 1, N]` from QWEN4_EXP_MOE_FP4) come back as the weights
    themselves and an `(es13 [EW, H/128, 2*IR], es2 [EW, IR/128, H])` pair in
    place of `es_mk`; the kernel bitcasts the weights to uint32 carriers.

    When `ex.stack_e` is `False`, returns the base 3D `Parameter` tensors
    `[EW, H, 2*IR]` and `[EW, IR, H]` directly without `.view(...)`, preserving
    `data_ptr()` and `storage_offset() == 0` with zero duplicate HBM.
    """
    experts = get_routed_experts(mlp)
    ew = g.EW(ex.R)
    ir = g.IR(ex.R)
    fp4mk = pool_alias.fp4_decode_experts()
    if fp4mk:
        if _F4X2 is not None and experts.w13_weight.dtype == _F4X2:
            # Per-channel FP4 experts (already requantized by `moe_decode` or a
            # previous pack) have `[EW, 1, 1, N]` scales (`numel == EW * N`);
            # block-128 FP4 (`QWEN4_EXP_MOE_FP4`) has `[EW, K/128, 1, N]`.
            pre_s13 = getattr(experts, "w13_weight_scale_inv", None)
            if pre_s13 is None:
                pre_s13 = getattr(experts, "w13_weight_scale", None)
            pre_s2 = getattr(experts, "w2_weight_scale_inv", None)
            if pre_s2 is None:
                pre_s2 = getattr(experts, "w2_weight_scale", None)
            per_channel_fp4 = (
                experts.w2_weight.dtype == _F4X2
                and pre_s13 is not None
                and pre_s2 is not None
                and int(pre_s13.numel()) == ew * 2 * ir
                and int(pre_s2.numel()) == ew * g.H
            )
            _need(
                per_channel_fp4,
                "VLLM_TPU_FP4_DECODE_EXPERTS requantizes fp8 experts; these are "
                "already block-128 fp4 (QWEN4_EXP_MOE_FP4): enable one of the two",
            )
        _fp4mk_requant_experts(experts)
    w13 = experts.w13_weight
    w2 = experts.w2_weight
    _need(
        int(w13.shape[0]) == ew,
        f"experts.w13_weight.shape[0]={w13.shape[0]} != EW={ew}",
    )
    _need(
        w13.is_contiguous() and w2.is_contiguous(),
        "expert weights must be contiguous for zero-copy views",
    )

    # Block-128 fp4 (QWEN4_EXP_MOE_FP4); FP4MK's per-channel fp4 takes `es_mk`.
    fp4 = w13.dtype == torch.float4_e2m1fn_x2 and not fp4mk
    _need(
        not (fp4 and ex.stack_e), "fp4 experts need per-layer (stack_e=False) operands"
    )
    if not ex.stack_e:
        e13_view = w13
        e2_view = w2
    else:
        t13 = g.H // tk_e13
        t2 = ir // tk_e2
        pk = 2 if w13.dtype == _F4X2 else 1
        e13_view = w13.view(ew, t13, tk_e13, 2 * ir // pk)
        e2_view = w2.view(ew, t2, tk_e2, g.H // pk)
    _need(
        e13_view.data_ptr() == w13.data_ptr() and e2_view.data_ptr() == w2.data_ptr(),
        "expert views must share storage with w13_weight / w2_weight",
    )

    s13_raw = getattr(experts, "w13_weight_scale_inv", None)
    if s13_raw is None:
        s13_raw = experts.w13_weight_scale
    s2_raw = getattr(experts, "w2_weight_scale_inv", None)
    if s2_raw is None:
        s2_raw = experts.w2_weight_scale

    if fp4:
        _need(
            w2.dtype == w13.dtype and s13_raw.dtype == torch.float32,
            "fp4 experts need fp4 w2 and fp32 block scales",
        )
        es13 = s13_raw.data.reshape(ew, g.H // 128, 2 * ir)
        es2 = s2_raw.data.reshape(ew, ir // 128, g.H)
        return e13_view, e2_view, (es13, es2)

    s13 = s13_raw.data.float().reshape(ew, 2 * ir)
    s2 = s2_raw.data.float().reshape(ew, g.H)
    es_cat = torch.cat([s13, s2], dim=-1).contiguous()
    es_mk = es_cat.unsqueeze(1).contiguous()
    return e13_view, e2_view, es_mk


__all__ = [
    "FP4MK_ENGAGED",
    "fp4mk_codes",
    "fp4mk_native",
    "fp4mk_requant",
    "get_routed_experts",
    "pack_expert_views_layer",
]
