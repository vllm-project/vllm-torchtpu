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

from typing import Any

import torch

from vllm_torchtpu.megakernel.core.errors import MegakernelLayoutError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec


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
    w13 = experts.w13_weight
    w2 = experts.w2_weight
    ew = g.EW(ex.R)
    ir = g.IR(ex.R)
    _need(
        int(w13.shape[0]) == ew,
        f"experts.w13_weight.shape[0]={w13.shape[0]} != EW={ew}",
    )
    _need(
        w13.is_contiguous() and w2.is_contiguous(),
        "expert weights must be contiguous for zero-copy views",
    )

    fp4 = w13.dtype == torch.float4_e2m1fn_x2
    _need(
        not (fp4 and ex.stack_e), "fp4 experts need per-layer (stack_e=False) operands"
    )
    if not ex.stack_e:
        e13_view = w13
        e2_view = w2
    else:
        t13 = g.H // tk_e13
        t2 = ir // tk_e2
        e13_view = w13.view(ew, t13, tk_e13, 2 * ir)
        e2_view = w2.view(ew, t2, tk_e2, g.H)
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


__all__ = ["get_routed_experts", "pack_expert_views_layer"]
