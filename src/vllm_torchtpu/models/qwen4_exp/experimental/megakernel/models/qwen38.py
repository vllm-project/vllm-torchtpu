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
"""Qwen3.8-Flash-Next (`qwen4_exp`) on the megakernel: geometry and segment spec.

The model is 48 layers `[GDN, GDN, GDN, QSA] x 12`, each layer two
hyper-connection (HC) sublayers (mixer, MoE) over a 4-stream residual. The
QSA attention core (indexer top-k on SparseCore, sparse attention) runs
outside the kernel, so one megakernel call is one *segment* between two QSA
cores, four kernel layers:

  j = 0      HC(QSA o_proj)  + HC(MoE)     layer 4s+3, after its attention core
  j = 1..3   HC(GDN)         + HC(MoE)     layers 4s+4 .. 4s+6

The core residual is the full 4-stream residual (`H = NHC * hidden`); the
sublayer blocks see the `hidden`-wide inner geometry. Dense weights are BF16
as in the checkpoint; routed experts are FP8 with per-channel scales.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import Any, ClassVar

from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.geometry import ModelGeometry
from vllm_torchtpu.megakernel.core.modules.gdn import GDNModule as GDNBlock
from vllm_torchtpu.megakernel.core.modules.hc import HCSublayer
from vllm_torchtpu.megakernel.core.modules.moe import MoEModule as MoEBlock
from vllm_torchtpu.megakernel.core.modules.moe.params import MoEParams
from vllm_torchtpu.megakernel.core.ops import BF16
from vllm_torchtpu.megakernel.core.ops import round_up as rup
from vllm_torchtpu.megakernel.core.spec import (
    LayerType,
    ModelSpec,
    Module,
    SwitchSlot,
    WeightDecl,
)

QWEN38_SEGMENT = "qwen38_segment"
SEGMENT_LAYERS = 4


def _col_chunk(H: int, cap: int = 1024) -> int:
    """Largest 128-multiple divisor of `H` that is at most `cap`."""
    return max(c for c in range(128, min(cap, H) + 1, 128) if H % c == 0)


@dataclass(frozen=True)
class Qwen38InnerGeometry(ModelGeometry):
    """Sublayer geometry: `ModelGeometry` with Qwen3.8's validity rules.

    `H` need not be a multiple of 1024 (Qwen3.8: 2560); the shared expert is
    padded so each rank's slice is a 128 multiple.
    """

    # Gate on the GDN output norm: Qwen3.8's `RMSNormGated` multiplies by
    # sigmoid(z) (Qwen3.5: silu(z)).
    gdn_gate: str = "sigmoid"

    # A partial last cycle (`L % att_every == 1`) is one QSA layer: the whole-step
    # kernel's cycles start at their QSA layer (`first="qsa"`, layers 3..47).
    @property
    def NATT(self) -> int:  # type: ignore[override]
        n, rem = divmod(self.L, self.att_every)
        return n + int(rem == 1 and self.att_every <= self.L)

    @property
    def NGDN(self) -> int:  # type: ignore[override]
        return self.L - self.NATT

    def check(self, ex: ExecSpec) -> None:
        R, B, T, M = ex.R, ex.B, ex.T, ex.M
        assert self.att_every > self.L or self.L % self.att_every in (0, 1)
        assert self.NH % R == 0 and R % self.NKV == 0
        assert self.E % R == 0 and B * self.TOPK <= 1280 and 1 <= B <= M <= 128
        assert self.E % 128 == 0 and self.E <= 1024 and (R & (R - 1)) == 0
        assert T >= 1 and B % T == 0, (B, T)
        for n in (self.H, self.HD, self.IR(R), self.ISR(R)):
            assert n % 128 == 0, n
        if self.NGDN > 0:
            assert self.KH % R == 0 and self.VH % R == 0 and self.VH % self.KH == 0
            lay = GDNBlock.lin_in_layout(self, R)
            assert lay.vh <= 64, lay.vh
            for n in (lay.KD, lay.VD, lay.QKV, lay.Z):
                assert n % 128 == 0, n


@dataclass(frozen=True)
class Qwen38Geometry:
    """Qwen3.8-Flash-Next architecture (HF `text_config`)."""

    L: int = 48
    att_every: int = 4
    H: int = 2560
    NH: int = 24
    NKV: int = 2
    HD: int = 256
    ROT: int = 64
    KH: int = 16
    VH: int = 48
    KD: int = 128
    VD: int = 128
    E: int = 512
    TOPK: int = 10
    I: int = 640  # noqa: E741
    IS: int = 640
    NHC: int = 4
    LOWRANK: int = 320
    eps: float = 1e-6
    gdn_l2_eps: float = 1e-6
    theta: float = 10_000_000.0

    @property
    def n_segments(self) -> int:
        """Kernel calls per step: one per QSA layer except the last (the tail)."""
        return self.L // self.att_every - 1

    def shared_inter_padded(self, R: int) -> int:
        """Shared-expert width padded so each rank's slice is a 128 multiple."""
        return rup(self.IS, 128 * R)

    def inner(
        self, R: int, L: int = SEGMENT_LAYERS, head: bool = False
    ) -> ModelGeometry:
        """Sublayer geometry seen by the GDN / MoE / o_proj blocks.

        A one-layer (tail) segment has no GDN layer (`att_every=1`); a head
        segment is all GDN layers (`att_every = L + 1`, so `NGDN = L`).
        """
        return Qwen38InnerGeometry(
            L=L,
            att_every=L + 1 if head else (self.att_every if L > 1 else 1),
            H=self.H,
            NH=self.NH,
            NKV=self.NKV,
            HD=self.HD,
            ROT=self.ROT,
            KH=self.KH,
            VH=self.VH,
            KD=self.KD,
            VD=self.VD,
            E=self.E,
            TOPK=self.TOPK,
            I=self.I,
            IS=self.shared_inter_padded(R),
            moe_tp=False,
            eps=self.eps,
            gdn_l2_eps=self.gdn_l2_eps,
            theta=self.theta,
        )


@dataclass(frozen=True)
class Qwen38ResidualGeometry:
    """Core geometry of a segment kernel: the 4-stream residual."""

    L: int
    H: int
    eps: float = 1e-6
    zero_centered_norm: bool = True

    def check(self, ex: ExecSpec) -> None:
        assert self.L >= 1 and self.H > 0 and self.H % 128 == 0, (self.L, self.H)
        assert ex.R >= 1 and (ex.R & (ex.R - 1)) == 0, ex.R
        assert 1 <= ex.B <= ex.M <= 128 and ex.T >= 1 and ex.B % ex.T == 0, ex


class _QSAPlaceholder(Module):
    """Lightweight placeholder for synthetic `inner_spec` layer counting (no QSA
    weights)."""

    name = "qsa_placeholder"
    reduction = "none"

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        del ctx, l, slot
        return None


def inner_spec(gi: ModelGeometry) -> ModelSpec:
    """Plain GDN/MoE `ModelSpec` on an inner geometry, for synthetic inputs."""
    gdn = GDNBlock(geometry=gi)
    moe = MoEBlock(geometry=gi, moe_tp=gi.moe_tp)
    if gi.NGDN == 0:
        slots: tuple[Any, ...] = (moe,)
    elif gi.NATT == 0:
        slots = (gdn, moe)
    else:
        mixer = SwitchSlot(
            "mixer",
            branches=(_QSAPlaceholder(), gdn),
            branch_counts=(1, gi.att_every - 1),
        )
        slots = (mixer, moe)
    return ModelSpec(
        name=QWEN38_SEGMENT,
        config=gi,
        layer_type=LayerType(name=QWEN38_SEGMENT, slots=slots),
    )


def moe_weight_dtypes() -> dict[str, str] | None:
    """Routed-expert dtypes of the served model: fp4 under QWEN4_EXP_MOE_FP4
    (block-128 FP4 experts requantized at load), else the fp8 default."""
    from vllm_torchtpu.models.qwen4_exp.experimental import envs as q_envs

    return {"e13": "fp4", "e2": "fp4"} if q_envs.QWEN4_EXP_MOE_FP4 else None


def _bf16(decls: list[WeightDecl], names: tuple[str, ...]) -> list[WeightDecl]:
    return [dataclasses.replace(w, dtype=BF16) if w.name in names else w for w in decls]


class Qwen38GDN(GDNBlock):
    """GDN with BF16 projections (scales `in_s` / `out_s` are ones)."""

    def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
        return _bf16(super().weights(g, ex), ("lin_in", "lin_out"))


class Qwen38MoE(MoEBlock):
    """MoE with a BF16 shared expert (scales `sh13_s` / `sh2_s` are ones).

    The routed-expert output is chunked by columns in `CH`-wide slices; the
    library derives `CH = min(1024, H)`, which must divide `H`. For `H = 2560`
    the chunk is the largest 128-multiple divisor of `H` up to 1024 (640).
    """

    _emits_xlayer_prefetch: ClassVar[bool] = True

    def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
        return _bf16(super().weights(g, ex), ("sh13", "sh2"))

    def plan_params(self, g: Any, ex: ExecSpec, plan: Any) -> MoEParams:
        ch = _col_chunk(g.H)
        if g.H % min(1024, g.H) == 0:
            return super().plan_params(g, ex, plan)
        # `derive_moe_params` reads `g.H` only for the chunk and the `H` field.
        mp = super().plan_params(dataclasses.replace(g, H=1024), ex, plan)
        return dataclasses.replace(mp, H=g.H, CH=ch)

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        pf = getattr(ctx, "xlayer_prefetch", None)
        mp: MoEParams = ctx.module_params(self.name)
        early_pf = bool(mp.small_batch_sparse and ctx.ex.NS <= 2 and pf is not None)
        if early_pf:
            pf(ctx, l)
        part = super().emit(ctx, l, slot)
        if not early_pf and part is not None and pf is not None:
            pf(ctx, l)
        return part


def segment_spec(
    g: Qwen38Geometry,
    R: int,
    *,
    L: int = SEGMENT_LAYERS,
    head: bool = True,
    pool_gdn: bool = False,
    gdn_prefetch: bool = False,
    tail: dict[str, Any] | None = None,
) -> ModelSpec:
    """`ModelSpec` of a head-group kernel (`L` linear-attention + MoE layers).

    `head=True`: the pure-GDN layers before the first QSA layer in `whole=1`
    serving. `head=False` only at `L = 1`: the MTP draft tail (`qwen38_mtp_tail`),
    the QSA layer's output projection of an attention computed outside the kernel
    (`QSAOutBlock` under an HC sublayer without mix) and the MoE; `tail`
    (`GreedyHead` options) adds the final HC mixer, `lm_head` and the per-rank
    greedy top token. Multi-layer QSA segments were replaced by `wholestep_spec`.
    """
    if not head:
        if L != 1:
            raise NotImplementedError(
                "Segment-mode QSA (head=False, L > 1) was removed; use wholestep_spec "
                "(whole=1). Only the L = 1 MTP draft tail remains."
            )
        return _mtp_tail_spec(g, R, tail)
    assert tail is None, "the greedy tail is the MTP draft's L=1 segment"
    if pool_gdn:
        from .qwen38_gdn_pool import Qwen38PoolGDN

        gdn_cls: Any = functools.partial(Qwen38PoolGDN, state_prefetch=gdn_prefetch)
    else:
        gdn_cls = Qwen38GDN
    gi = g.inner(R, L, head=True)
    hc = dict(inner_geometry=gi, nhc=g.NHC, lowrank=g.LOWRANK)
    mixer: Any = HCSublayer(gdn_cls(geometry=gi), ar_slot=0, **hc)
    moe = HCSublayer(
        Qwen38MoE(geometry=gi, moe_tp=False, weight_dtypes=moe_weight_dtypes()),
        ar_slot=1,
        emit_residual=True,
        **hc,
    )
    return ModelSpec(
        name=QWEN38_SEGMENT,
        config=Qwen38ResidualGeometry(L=L, H=g.NHC * g.H, eps=g.eps),
        layer_type=LayerType(name=QWEN38_SEGMENT, slots=(mixer, moe)),
    )


def _mtp_tail_spec(g: Qwen38Geometry, R: int, tail: dict[str, Any] | None) -> ModelSpec:
    """`segment_spec(head=False, L=1)`: the MTP draft layer after attention."""
    from .qwen38_qsa_out import QSAOutBlock

    gi = g.inner(R, 1, False)
    hc = dict(inner_geometry=gi, nhc=g.NHC, lowrank=g.LOWRANK)
    mixer = HCSublayer(QSAOutBlock(), mix=False, ar_slot=0, **hc)
    moe = HCSublayer(
        Qwen38MoE(geometry=gi, moe_tp=False), ar_slot=1, emit_residual=True, **hc
    )
    slots: tuple = (mixer, moe)
    if tail is not None:
        from ..wholestep.tail import GreedyHead

        slots = slots + (HCSublayer(GreedyHead(**tail), allreduce=False, **hc),)
    return ModelSpec(
        name=QWEN38_SEGMENT,
        config=Qwen38ResidualGeometry(L=1, H=g.NHC * g.H, eps=g.eps),
        layer_type=LayerType(name=QWEN38_SEGMENT, slots=slots),
    )


FULL = Qwen38Geometry()
# Tiny geometry with production per-rank GDN shapes at R=2 (2 k-heads, 6 v-heads).
TINY = Qwen38Geometry(
    L=8, H=256, NH=6, KH=4, VH=12, E=128, TOPK=4, I=128, IS=128, LOWRANK=64
)
