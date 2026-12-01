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

from ..blocks.hc import HCSublayer
from ..models.qwen38 import (
    QWEN38_SEGMENT,
    Qwen38GDN,
    Qwen38Geometry,
    Qwen38MoE,
    Qwen38ResidualGeometry,
)
from ..spec import LayerType, ModelSpec, SwitchSlot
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
    dense_fp8: bool = False,
    tail_hc_fp8: bool = False,
    gdn_prefetch: bool = False,
    gdn_ckpt_write: bool = False,
    expert_slots: int = 0,
    gdn_ids_rows: tuple[int, int] | None = None,
) -> ModelSpec:
    """`L` (a multiple of `att_every`) layers starting at a group boundary (layer 0 =
    GDN).

    `hc_fp8`: FP8 mix weights for the layers' HC(mixer) and HC(MoE) sublayers
    (`HCSublayer(fp8_weights=True)`); `tail_hc_fp8`: the same for the tail's final
    HC mixer (`tail`; else BF16).
    `dense_fp8`: FP8 dense projections with per-column scales for the layers' GDN
    `lin_in` / `lin_out`, QSA `qkvg` / `idx_w` / `o_proj` and shared expert; the router
    and the tail stay BF16.
    `gdn_prefetch` (`pool_gdn`): `Qwen38PoolGDN(state_prefetch=True)`; `gdn_ckpt_write`
    (`pool_gdn`): `Qwen38PoolGDN(ckpt_write=True)`; `gdn_ids_rows` (`pool_gdn`):
    `Qwen38PoolGDN(ids_rows=...)`.
    `expert_slots`: routed-expert slots per rank (`MoEBlock` `e_slots`); above the
    rank's own `E / R` experts the extra slots hold copies of other ranks' experts,
    in their own operands (`split_copies`), placed per step by the MoE block (0: none).

    `indexed`: `QSAFullIndexedBlock` options (`max_groups`, `pages_per_seq`) — the
    indexer,
    top-K and compaction run in-kernel instead of taking a selection as input.
    """
    # `first="qsa"` may end on a partial cycle of its QSA layer (layers 3..47:
    # VLLM_TPU_MK_WHOLE_L45).
    assert L % g.att_every == 0 or (first == "qsa" and L % g.att_every == 1), (
        L,
        g.att_every,
    )
    if pool_gdn:
        from ..models.qwen38_gdn_pool import Qwen38PoolGDN

        gdn_cls: Any = functools.partial(
            Qwen38PoolGDN,
            state_prefetch=gdn_prefetch,
            ckpt_write=gdn_ckpt_write,
            ids_rows=gdn_ids_rows,
        )
    else:
        assert gdn_ids_rows is None, "block-id tables are pool GDN operands"
        gdn_cls = Qwen38GDN
    qsa = dict(qsa or {}, fp8_weights=dense_fp8)
    gi = g.inner(R, L)  # L = 1: one QSA layer, no GDN
    hc = dict(inner_geometry=gi, nhc=g.NHC, lowrank=g.LOWRANK)
    hcl = dict(hc, fp8_weights=hc_fp8)  # the layers' sublayers (not the tail)
    gdn = HCSublayer(gdn_cls(geometry=gi, fp8_weights=dense_fp8), ar_slot=0, **hcl)
    if indexed is not None and step:  # stage C: + the step's own tokens and group
        from .qsa_full_c import QSAFullStepBlock

        qsa_block: Any = QSAFullStepBlock(**indexed, **qsa)
    elif indexed is not None:  # stage B: the indexer and selection in-kernel
        from .qsa_full_b import QSAFullIndexedBlock

        qsa_block = QSAFullIndexedBlock(**indexed, **qsa)
    else:
        qsa_block = QSAFullBlock(**qsa)
    attn = HCSublayer(qsa_block, ar_slot=0, **hcl)
    # Counts are per cycle (period = att_every): branch 0 runs at l % period < c0.
    # `first="qsa"`
    # starts the kernel at a QSA layer (model layers 3 .. 3+L-1: the cycle QSA, GDN,
    # GDN, GDN),
    # so the head (layers 0-2, with PLE before layer 1) can stay a separate call.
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
    gm = dataclasses.replace(gi, e_slots=expert_slots) if expert_slots else gi
    moe = HCSublayer(
        Qwen38MoE(
            geometry=gm,
            moe_tp=False,
            split_copies=bool(expert_slots),
            fp8_shared=dense_fp8,
        ),
        ar_slot=1,
        emit_residual=True,
        **dict(hcl, inner_geometry=gm),
    )
    slots: tuple = (mixer, moe)
    if (
        tail is not None
    ):  # + final HC mixer, lm_head, per-rank greedy top token (L = 1 only)
        from .tail import GreedyHead

        assert L == 1, L
        slots = slots + (
            HCSublayer(
                GreedyHead(**tail), allreduce=False, fp8_weights=tail_hc_fp8, **hc
            ),
        )
    return ModelSpec(
        name=WHOLESTEP,
        config=Qwen38ResidualGeometry(L=L, H=g.NHC * g.H, eps=g.eps),
        layer_type=LayerType(name=QWEN38_SEGMENT, slots=slots),
        positions=False,
    )
