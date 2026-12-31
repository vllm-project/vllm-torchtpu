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

from vllm_torchtpu.megakernel.adapter.weight_source import (
    VLLMWeightSource,
)
from vllm_torchtpu.megakernel.adapter.weight_source import (
    get_routed_experts as _get_routed_experts,
)
from vllm_torchtpu.megakernel.core.errors import MegakernelLayoutError
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.modules.moe import MoEModule
from vllm_torchtpu.megakernel.core.weights import load_module_layer


def get_routed_experts(mlp: Any) -> Any:
    """Locate both expert weights, raising `MegakernelLayoutError` if missing."""
    try:
        return _get_routed_experts(mlp)
    except ValueError as exc:
        raise MegakernelLayoutError(str(exc)) from exc


def pack_expert_views_layer(
    mlp: Any,
    g: Any,
    ex: ExecSpec,
    tk_e13: int,
    tk_e2: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bind this rank's already-sharded FP8 routed experts for a segment.

    Unstacked weights retain the original 3D parameters. Tiled 4D views also
    alias the inputs, but stacking across layers allocates a new buffer.
    The fused FP32 scales always have their own buffer.
    """
    experts = get_routed_experts(mlp)
    source = VLLMWeightSource.from_layers([mlp])
    moe = MoEModule(prefix="", geometry=g)
    decls = [d for d in moe.hf_params() if d.transform.expert_axis is not None]
    weights = [wd for wd in moe.weights(g, ex) if wd.name in ("e13", "e2", "es")]
    try:
        packed, _ = load_module_layer(
            source,
            decls,
            weights,
            ex,
            module_name=moe.name,
            tk={"e13": tk_e13, "e2": tk_e2},
            lyr=0,
            ord_idx=0,
            tp_rank=0,
        )
    except ValueError as exc:
        raise MegakernelLayoutError(str(exc)) from exc
    e13, e2 = packed["e13"], packed["e2"]
    if (
        e13.data_ptr() != experts.w13_weight.data_ptr()
        or e2.data_ptr() != experts.w2_weight.data_ptr()
    ):
        raise MegakernelLayoutError("expert packing must preserve weight storage")
    return e13, e2, packed["es"]


__all__ = ["get_routed_experts", "pack_expert_views_layer"]
