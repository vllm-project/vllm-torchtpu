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
"""`GDNModule` build-time parameters, tunables and their derivation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax.numpy as jnp

from ...errors import MegakernelConfigError
from ...exec_spec import ExecSpec, NumericsClass, register_tunables
from ...ops import BF16, F32, round_up
from ...pool.config import cache_exec
from .gate import validate_gdn_gate


@dataclass(frozen=True)
class GDNLinInLayout:
    """Column layout `[qkv | z | b (0:vh) | a (64:64+vh)]` of `lin_in` / `ybuf`."""

    kh: int
    vh: int
    KD: int
    VD: int
    QKV: int
    Z: int
    BA: int
    A_OFF: int
    BA_PAD: int
    NLI: int


@dataclass(frozen=True)
class GDNParams:
    """Module-local parameters owned and computed by `GDNModule.plan_params`."""

    kh: int
    vh: int
    KD: int
    VD: int
    QKV: int
    Z: int
    BA: int
    A_OFF: int
    BA_PAD: int
    NLI: int
    H: int
    CR: int
    HR: int
    GCH: bool
    CB: int
    NF: int
    TR: int
    NCH: int
    NRB: int
    CBV: int
    NGDN: int
    eps: float
    zero_centered_norm: bool
    l2_eps: float = 1e-6
    NGI: int = 0
    NGO: int = 0
    G_PER_ATT: int = 0
    REC_PAGES: int = 4
    GDN_PAGES: int = 5
    SSM_U32_CAP: int = 512
    ssm_u32_rows: int = 0
    # Recurrent state dtype in HBM / VMEM (`recb`): bf16 (default) or f32. The
    # update itself always runs in f32.
    rec_dtype: Any = BF16
    qkv_128: int = 0
    A_conv: int = 16
    conv8_rows: int = 0
    ckpt_is_3d: bool = True
    roff_is_2d: bool = True
    K_ckpt: int = 1
    ckpt_t_off: int = 0
    GPR: bool = False
    GCONV_ROWS: int = 0
    conv_is_f32: bool = False
    conv_stage: bool = False
    head_major: bool = False
    gate: str = "silu"
    in_scaled: bool = True
    out_scaled: bool = True
    # Pool layout of the model's pool backend (set only for pool I/O: GPR or
    # fused); the slot geometry above and `page_base` come from it.
    pool_layout: Any = None


@dataclass(frozen=True)
class GDNTunables:
    """`GDNModule` knobs (`Tiles.modules["gdn"]`); `NUMERICS` classes each field."""

    gdn_rows: int = 8  # State row chunk size of the chunked (`GCH`) path
    gdn_bufs: int = 3  # State ring depth of the chunked path
    # Opt-in performance flags (off by default; named profiles turn them on).
    conv_stage: bool = False  # Stage fused-path conv taps through VMEM `sb`
    # Head-major recurrence (per-head state update; reassociates the sums)
    gdn_head_major: bool = False

    # `exact`: moving the field keeps hidden states and caches bit-identical
    # (scheduling only); `approx`: changes or may change the arithmetic.
    NUMERICS: ClassVar[dict[str, NumericsClass]] = {
        "gdn_rows": "approx",  # chunked state rows (GCH)
        "gdn_bufs": "exact",  # state ring depth (scheduling)
        "conv_stage": "approx",  # fused-path conv staging
        "gdn_head_major": "approx",  # head-major state update (reassociates)
    }


register_tunables("gdn", GDNTunables)


def gdn_lin_in_layout(g: Any, ex_or_r: ExecSpec | int) -> GDNLinInLayout:
    """Return shared column offsets for `lin_in` (`[qkv | z | b | a]`)."""
    R = ex_or_r.R if isinstance(ex_or_r, ExecSpec) else int(ex_or_r)
    kh = g.KH // R
    vh = g.VH // R
    KD, VD = g.KD, g.VD
    qkv = 2 * kh * KD + vh * VD
    z = vh * VD
    ba = qkv + z
    ba_pad = 128
    return GDNLinInLayout(
        kh=kh,
        vh=vh,
        KD=KD,
        VD=VD,
        QKV=qkv,
        Z=z,
        BA=ba,
        A_OFF=ba + 64,
        BA_PAD=ba_pad,
        NLI=ba + ba_pad,
    )


def derive_params(
    g: Any,
    ex: ExecSpec,
    plan: Any,
    tt: GDNTunables,
    name: str,
    *,
    gate: str | None = None,
    in_scaled: bool = True,
    out_scaled: bool = True,
    rec_dtype: Any = BF16,
) -> GDNParams:
    """`GDNParams` for geometry `g` under `ex` and the module's tunables `tt`."""
    eff_gate = validate_gdn_gate(
        gate if gate is not None else getattr(g, "gdn_gate", "silu"),
        MegakernelConfigError,
    )
    tiles = ex.resolve_tiles(g)
    R, B, T = ex.R, ex.B, ex.T
    if ex.VER and tiles.inplace:
        raise MegakernelConfigError(
            "GDN verify returns per-token checkpoints: inplace=True is not supported"
        )
    if g.KH % R != 0 or g.VH % R != 0:
        raise MegakernelConfigError(
            f"GDN KH ({g.KH}) and VH ({g.VH}) must be divisible by R ({R})"
        )
    if g.VH % g.KH != 0:
        raise MegakernelConfigError(f"GDN VH ({g.VH}) must be divisible by KH ({g.KH})")
    lay = gdn_lin_in_layout(g, ex)
    if lay.vh > 64:
        raise MegakernelConfigError(
            f"GDN b|a gate lanes require vh <= 64, got vh={lay.vh} (VH={g.VH}, R={R})"
        )
    for dim_name, dim_val in (
        ("H", g.H),
        ("KD", lay.KD),
        ("VD", lay.VD),
        ("QKV", lay.QKV),
        ("Z", lay.Z),
    ):
        if dim_val % 128 != 0:
            raise MegakernelConfigError(
                f"GDN {dim_name} must be a multiple of 128, got {dim_name}={dim_val}"
            )

    CR = round_up(3 * B, 8)
    HR = round_up(3 + T, 8)

    ngdn = plan.module_layer_counts.get(name, 0)
    GCH = (
        (ex.WIDE or bool(cache_exec(ex).GPR))
        and tt.gdn_rows > 0
        and ngdn > 0
        and not cache_exec(ex).FUSED
    )
    if GCH and tt.gdn_head_major and 2 * lay.kh > lay.vh:
        raise MegakernelConfigError(
            f"GDN gdn_head_major=True requires 2 * kh <= vh on the chunked "
            f"recurrence path, got kh={lay.kh}, vh={lay.vh} "
            f"(KH={g.KH}, VH={g.VH}, R={R})"
        )
    CB = tt.gdn_rows if GCH else B
    if GCH and CB % 8 != 0:
        raise MegakernelConfigError(
            f"GDN gdn_rows must be a multiple of 8, got gdn_rows={tt.gdn_rows}"
        )
    if GCH and ex.VER and CB % T != 0:
        raise MegakernelConfigError(
            f"GDN gdn_rows ({CB}) must be a multiple of T ({T})"
        )
    NF, TR = divmod(B, CB)
    NCH = NF + int(TR > 0)
    NRB = min(tt.gdn_bufs, NCH)
    if GCH and NCH > 1 and NRB < 2:
        raise MegakernelConfigError(
            f"GDN state ring requires gdn_bufs >= 2 (got {tt.gdn_bufs})"
        )
    CBV = CB * lay.vh

    GPR = bool(cache_exec(ex).GPR and GCH and ex.VER)
    if cache_exec(ex).GPR and not GPR:
        raise MegakernelConfigError(
            f"GDN pool_gather=True requires the paged chunked verify path "
            f"(T > 1, GCH=True, fused_pool_io=False), got B={B}, T={T}, "
            f"gdn_rows={tt.gdn_rows}, fused_pool_io={cache_exec(ex).FUSED}"
        )

    g_per_att = max(0, getattr(g, "att_every", 1) - 1)
    rec_isz = jnp.dtype(rec_dtype).itemsize
    if rec_isz not in (2, 4):
        raise MegakernelConfigError(
            f"GDN recurrent state must be bf16 or f32, got {jnp.dtype(rec_dtype)}"
        )
    ssm_u32_rows = (lay.vh * lay.KD * rec_isz) // 4
    if rec_isz == 4 and cache_exec(ex).FUSED:
        # The fused pool I/O backend (`fused_io_hook`) stages bf16 states.
        raise MegakernelConfigError(
            "GDN f32 recurrent state is not implemented for fused pool I/O "
            "(fused_pool_io=True); use the split or in-kernel gather path"
        )
    REC_PAGES = max(4, (ssm_u32_rows + 127) // 128)
    GDN_PAGES = REC_PAGES + 1
    SSM_U32_CAP = REC_PAGES * 128
    pool_layout = None
    if cache_exec(ex).FUSED or GPR:
        pool_layout = checked_pool_layout(plan, ex, g_per_att, ssm_u32_rows, g)
        if jnp.dtype(pool_layout.rec_dtype) != jnp.dtype(rec_dtype):
            raise MegakernelConfigError(
                f"GDN in-kernel pool I/O: the module's recurrent state is "
                f"{jnp.dtype(rec_dtype)}, but the pool layout stores "
                f"{jnp.dtype(pool_layout.rec_dtype)}"
            )
        REC_PAGES = pool_layout.rec_pages_per_slot
        GDN_PAGES = pool_layout.pages_per_slot
        SSM_U32_CAP = pool_layout.rec_u32_rows
        g_per_att = pool_layout.slots_per_pool

    conv_is_f32 = pool_layout is not None and jnp.dtype(
        pool_layout.conv_dtype
    ) == jnp.dtype(F32)
    conv_itemsize = 4 if conv_is_f32 else 2
    gconv_rows = (HR * lay.QKV * conv_itemsize) // (4 * 128)
    if GPR and cache_exec(ex).page_size != 128:
        raise MegakernelConfigError(
            "GDN GPR requires page_size == 128, got "
            f"page_size={cache_exec(ex).page_size}"
        )
    if GPR and (HR * lay.QKV * conv_itemsize) % (4 * 128) != 0:
        raise MegakernelConfigError(
            f"GDN GPR conv byte size ({HR * lay.QKV * conv_itemsize}) must be "
            f"divisible by 512 (HR={HR}, QKV={lay.QKV}, itemsize={conv_itemsize})"
        )
    gpr_limit = pool_layout.gpr_conv_row_limit if pool_layout is not None else 64
    if GPR and gconv_rows > gpr_limit:
        raise MegakernelConfigError(
            f"GDN GPR gconv_rows={gconv_rows} exceeds limit {gpr_limit}"
        )

    qkv_128 = lay.QKV // 128
    A_conv = round_up(3 + T, 8) if conv_is_f32 else max(16, round_up(3 + T, 8))
    conv8_rows = A_conv * qkv_128
    NGI = min(ex.NS, 8) if cache_exec(ex).FUSED else 0
    NGO = min(ex.NS, 2) if cache_exec(ex).FUSED else 0
    K_ckpt = cache_exec(ex).ckpt_k if cache_exec(ex).ckpt_k > 0 else T
    ckpt_t_off = K_ckpt - T if K_ckpt > T else 0

    return GDNParams(
        kh=lay.kh,
        vh=lay.vh,
        KD=lay.KD,
        VD=lay.VD,
        QKV=lay.QKV,
        Z=lay.Z,
        BA=lay.BA,
        A_OFF=lay.A_OFF,
        BA_PAD=lay.BA_PAD,
        NLI=lay.NLI,
        H=g.H,
        CR=CR,
        HR=HR,
        GCH=GCH,
        CB=CB,
        NF=NF,
        TR=TR,
        NCH=NCH,
        NRB=NRB,
        CBV=CBV,
        NGDN=ngdn,
        eps=g.eps,
        zero_centered_norm=bool(g.zero_centered_norm),
        l2_eps=float(g.gdn_l2_eps),
        NGI=NGI,
        NGO=NGO,
        G_PER_ATT=g_per_att,
        REC_PAGES=REC_PAGES,
        GDN_PAGES=GDN_PAGES,
        SSM_U32_CAP=SSM_U32_CAP,
        ssm_u32_rows=ssm_u32_rows,
        rec_dtype=rec_dtype,
        qkv_128=qkv_128,
        A_conv=A_conv,
        conv8_rows=conv8_rows,
        ckpt_is_3d=not cache_exec(ex).ckpt_2d,
        roff_is_2d=not cache_exec(ex).roff_1d,
        K_ckpt=K_ckpt,
        ckpt_t_off=ckpt_t_off,
        GPR=GPR,
        GCONV_ROWS=gconv_rows,
        conv_is_f32=conv_is_f32,
        conv_stage=bool(tt.conv_stage),
        head_major=bool(tt.gdn_head_major),
        gate=eff_gate,
        in_scaled=bool(in_scaled),
        out_scaled=bool(out_scaled),
        pool_layout=pool_layout,
    )


def checked_pool_layout(
    plan: Any, ex: ExecSpec, g_per_att: int, ssm_u32_rows: int, g: Any
) -> Any:
    """The model's `PoolLayout`, checked against this module's geometry.

    In-kernel pool I/O (GPR / fused) reads checkpoint slots straight from
    the pools, so the slot geometry must come from the pool backend's
    layout; raise `MegakernelConfigError` when it can't serve this module.
    """
    pb = plan.model_spec.cache_backend
    if pb is None or pb.layout is None:
        raise MegakernelConfigError(
            f"GDN in-kernel pool I/O needs a pool backend with a layout on "
            f"ModelSpec {plan.model_spec.name!r}"
        )
    layout = pb.layout
    layout.validate(ex)
    for layout_attr, geom_attr in (
        ("kh", "KH"),
        ("vh", "VH"),
        ("KD", "KD"),
        ("VD", "VD"),
    ):
        l_val = getattr(layout, layout_attr)
        g_val = getattr(g, geom_attr)
        if l_val != g_val:
            raise MegakernelConfigError(
                f"GDN in-kernel pool I/O: module geometry has "
                f"{geom_attr}={g_val}, but the pool layout has "
                f"{layout_attr}={l_val}"
            )
    if g_per_att <= 0 or layout.slots_per_pool != g_per_att:
        raise MegakernelConfigError(
            f"GDN in-kernel pool I/O: {g_per_att} recurrent layer(s) per "
            f"attention layer, but the pool layout has "
            f"slots_per_pool={layout.slots_per_pool}"
        )
    if ssm_u32_rows > layout.rec_u32_rows:
        raise MegakernelConfigError(
            f"GDN recurrent state ({ssm_u32_rows} u32 rows per rank) exceeds "
            f"the pool layout's recurrent slot ({layout.rec_u32_rows} rows)"
        )
    return layout
