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


def _has_expert_weights(mod: Any) -> bool:
    return hasattr(mod, "w13_weight") and hasattr(mod, "w2_weight")


def get_routed_experts(mlp: Any) -> Any:
    """Return the routed-experts module holding `w13_weight` / `w2_weight`."""
    experts = getattr(mlp, "experts", None)
    if experts is not None:
        routed = getattr(experts, "routed_experts", None)
        target = routed if routed is not None else experts
    else:
        target = mlp
    if _has_expert_weights(target):
        return target
    raise MegakernelLayoutError(
        f"cannot locate routed experts (w13_weight/w2_weight) on {type(mlp).__name__}"
    )


def _extract_per_channel_scale(
    experts: Any,
    prefix: str,
    ew: int,
    out_dim: int,
) -> torch.Tensor:
    raw = getattr(experts, f"{prefix}_weight_scale_inv", None)
    if raw is None:
        raw = getattr(experts, f"{prefix}_weight_scale", None)
    _need(
        raw is not None,
        f"experts missing per-channel scale "
        f"({prefix}_weight_scale_inv / {prefix}_weight_scale)",
    )
    assert raw is not None
    t = raw.data
    _need(
        t.ndim >= 2
        and int(t.shape[0]) == ew
        and int(t.shape[-1]) == out_dim
        and int(t.numel()) == ew * out_dim,
        f"experts {prefix} scale shape {tuple(t.shape)} is not per-channel "
        f"(expected leading EW={ew}, trailing {out_dim}, numel={ew * out_dim})",
    )
    return t.float().reshape(ew, out_dim)


def pack_expert_views_layer(
    mlp: Any,
    g: Any,
    ex: ExecSpec,
    tk_e13: int,
    tk_e2: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract per-layer routed expert weights (`e13`, `e2`) and scales (`es_mk`).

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
        tuple(w13.shape) == (ew, g.H, 2 * ir),
        f"experts.w13_weight.shape={tuple(w13.shape)} != "
        f"({ew}, {g.H}, {2 * ir}) (EW={ew})",
    )
    _need(
        tuple(w2.shape) == (ew, ir, g.H),
        f"experts.w2_weight.shape={tuple(w2.shape)} != ({ew}, {ir}, {g.H}) (EW={ew})",
    )
    _need(
        w13.is_contiguous() and w2.is_contiguous(),
        "expert weights must be contiguous for zero-copy views",
    )

    if not ex.stack_e:
        e13_view = w13
        e2_view = w2
    else:
        _need(
            tk_e13 > 0 and g.H % tk_e13 == 0,
            f"H={g.H} must be a positive multiple of tk_e13={tk_e13}",
        )
        _need(
            tk_e2 > 0 and ir % tk_e2 == 0,
            f"IR={ir} must be a positive multiple of tk_e2={tk_e2}",
        )
        t13 = g.H // tk_e13
        t2 = ir // tk_e2
        e13_view = w13.view(ew, t13, tk_e13, 2 * ir)
        e2_view = w2.view(ew, t2, tk_e2, g.H)
    _need(
        e13_view.data_ptr() == w13.data_ptr() and e2_view.data_ptr() == w2.data_ptr(),
        "expert views must share storage with w13_weight / w2_weight",
    )

    s13 = _extract_per_channel_scale(experts, "w13", ew, 2 * ir)
    s2 = _extract_per_channel_scale(experts, "w2", ew, g.H)
    es_cat = torch.cat([s13, s2], dim=-1).contiguous()
    es_mk = es_cat.unsqueeze(1).contiguous()
    return e13_view, e2_view, es_mk


__all__ = [
    "get_routed_experts",
    "pack_expert_views_layer",
]
