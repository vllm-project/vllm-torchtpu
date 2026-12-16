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
"""`ModelSpec` of the whole-step kernel: `L` layers of `[GDN, GDN, GDN, QSA]` groups.

Unlike `qwen38.segment_spec`, the QSA layer is a full layer (`QSAFullBlock`
under an HC sublayer that mixes in-kernel), so the layer loop runs straight
through every group with no XLA work between QSA cores. Layer `l` is a GDN
layer when `l % att_every < att_every - 1`, the QSA layer otherwise; every layer
has the HC(MoE) sublayer. `L = 48` is the full model; the prototype uses `L = 8`
(two groups).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

from vllm_torchtpu.megakernel.core.modules.hc import HCSublayer
from vllm_torchtpu.megakernel.core.spec import LayerType, ModelSpec, SwitchSlot

from .._core_compat import make_hc_sublayer
from ..models.qwen38 import (
    QWEN38_SEGMENT,
    Qwen38GDN,
    Qwen38Geometry,
    Qwen38MoE,
    Qwen38ResidualGeometry,
    moe_weight_dtypes,
)
from .qsa_full import QSAFullBlock

WHOLESTEP = "qwen38_wholestep"


def wholestep_spec(
    g: Qwen38Geometry,
    R: int,
    *,
    L: int = 8,
    pool_gdn: bool = False,
    qsa: dict[str, Any] | None = None,
    indexed: dict[str, Any] | None = None,
    step: bool = False,
    first: str = "gdn",
    tail: dict[str, Any] | None = None,
    hc_fp8: bool = False,
    hc_moe_fused: bool = False,
    hc_mixer_fused: bool = False,
    gdn_prefetch: bool = False,
    expert_slots: int = 0,
) -> ModelSpec:
    """`L` (a multiple of `att_every`) layers starting at a group boundary.

    `hc_fp8`: FP8 mix weights for the layers' HC(mixer) and HC(MoE) sublayers
    (`HCSublayer(fp8_weights=True)`); the tail's HC (`tail`) stays BF16.
    `hc_moe_fused`: paired FP8 up-projections on HC(MoE) (`VLLM_TPU_MK_HC_MOE_FUSED`).
    `hc_mixer_fused`: paired FP8 up-projections on HC(GDN)/HC(QSA)
    (`VLLM_TPU_MK_HC_MIXER_FUSED`).
    `gdn_prefetch` (`pool_gdn`): `Qwen38PoolGDN(state_prefetch=True)`.
    `expert_slots` (VLLM_TPU_MK_EXPERT_COPIES): routed-expert slots per rank
    (`MoEModule` `e_slots`); above the rank's own `E / R` experts the extra slots hold
    copies of other ranks' experts, in their own operands (`split_copies`), placed per
    step by the MoE module (0: none, the spec is unchanged).
    `indexed`: `QSAFullIndexedBlock` options (`max_groups`, `pages_per_seq`).
    """
    assert L % g.att_every == 0 or (first == "qsa" and L % g.att_every == 1), (
        L,
        g.att_every,
    )
    if pool_gdn:
        from ..models.qwen38_gdn_pool import Qwen38PoolGDN

        gdn_cls: Any = functools.partial(Qwen38PoolGDN, state_prefetch=gdn_prefetch)
    else:
        gdn_cls = Qwen38GDN
    gi = g.inner(R, L)  # L = 1: one QSA layer, no GDN
    hc: dict[str, Any] = dict(inner_geometry=gi, nhc=g.NHC, lowrank=g.LOWRANK)
    hcl: dict[str, Any] = dict(hc, fp8_weights=hc_fp8)  # layer sublayers (not tail)
    mixer_fused_up = bool(hc_mixer_fused and hc_fp8)
    gdn = make_hc_sublayer(
        gdn_cls(geometry=gi), ar_slot=0, fused_up=mixer_fused_up, **hcl
    )
    if indexed is not None and step:  # stage C: + the step's own tokens and group
        from .qsa_full_c import QSAFullStepBlock, QSAFullStepGroupBlock
        from .qsa_full_l47f import lean_step_block
        from .qsa_full_twin import TWIN_KEYS, twin_step_block

        qsa_block: Any = twin_step_block(indexed, qsa)
        if qsa_block is None:
            lean_indexed = (
                {k: v for k, v in indexed.items() if k not in TWIN_KEYS}
                if any(k in indexed for k in TWIN_KEYS)
                else indexed
            )
            qsa_block = lean_step_block(lean_indexed, qsa)
            if qsa_block is None:
                cls = (
                    QSAFullStepGroupBlock
                    if int(lean_indexed.get("dcp", 1) or 1) > 2
                    else QSAFullStepBlock
                )
                qsa_block = cls(**lean_indexed, **(qsa or {}))
    elif indexed is not None:  # stage B: the indexer and selection in-kernel
        from .qsa_full_b import QSAFullIndexedBlock

        qsa_block = QSAFullIndexedBlock(**indexed, **(qsa or {}))
    else:
        qsa_block = QSAFullBlock(**(qsa or {}))
    attn = make_hc_sublayer(qsa_block, ar_slot=0, fused_up=mixer_fused_up, **hcl)
    if L == 1:  # the last model layer (47): QSA only
        mixer: Any = attn
    elif first == "qsa":
        mixer = SwitchSlot(
            "mixer", branches=(attn, gdn), branch_counts=(1, g.att_every - 1)
        )
    else:
        mixer = SwitchSlot(
            "mixer", branches=(gdn, attn), branch_counts=(g.att_every - 1, 1)
        )
    from ... import hxsmall

    if expert_slots:
        gm = dataclasses.replace(gi, e_slots=expert_slots)
        moe = make_hc_sublayer(
            Qwen38MoE(
                geometry=gm,
                moe_tp=False,
                weight_dtypes=moe_weight_dtypes(),
                split_copies=True,
            ),
            ar_slot=1,
            emit_residual=True,
            fused_up=bool(hc_moe_fused and hc_fp8),
            ar0st=hxsmall.on("VLLM_TPU_HXS_AR0ST"),
            **dict(hcl, inner_geometry=gm),
        )
    else:
        moe = make_hc_sublayer(
            Qwen38MoE(geometry=gi, moe_tp=False, weight_dtypes=moe_weight_dtypes()),
            ar_slot=1,
            emit_residual=True,
            fused_up=bool(hc_moe_fused and hc_fp8),
            ar0st=hxsmall.on("VLLM_TPU_HXS_AR0ST"),
            **hcl,
        )
    slots: tuple = (mixer, moe)
    if (
        tail is not None
    ):  # + final HC mixer, lm_head, per-rank greedy top token (L = 1 only)
        from .tail import GreedyHead

        assert L == 1, L
        slots = slots + (HCSublayer(GreedyHead(**tail), allreduce=False, **hc),)
    return ModelSpec(
        name=WHOLESTEP,
        config=Qwen38ResidualGeometry(L=L, H=g.NHC * g.H, eps=g.eps),
        layer_type=LayerType(name=QWEN38_SEGMENT, slots=slots),
    )
