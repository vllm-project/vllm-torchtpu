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
"""MoE module (`MoEModule`): router, EP/TP dedup, shared and piped routed experts."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ...decls import (
    FrozenDict,
    HFParamDecl,
    ModuleBinding,
    ResolvedModuleGeometry,
    normalize_weight_dtypes,
)
from ...dma import pool_alias
from ...errors import MegakernelConfigError
from ...exec_spec import ExecSpec
from ...module import Module
from ...ops import BF16, F32, FP8, I32, round_up
from ...spec import ExtraInput, SmallField, WeightDecl
from .context import MoEEmit
from .decls import (
    MOE_FIELD_ALIASES,
    MOE_FP4_WEIGHT_NAMES,
    MOE_GEOMETRY_FIELDS,
    MOE_GEOMETRY_METHODS,
    MOE_OPTIONS,
    MOE_PARAM_NAMES,
    MOE_WEIGHT_NAMES,
    moe_hf_params,
    resolve_moe_binding,
    validate_moe_options,
)
from .experts import (
    FP4_BLOCK,
    FP4_PACK,
    ar0s_supported,
    expert,
    experts_ar0s,
    experts_piped,
    experts_piped_ep,
    swiglu_bf16,
)
from .kern_route import kern_route_vec_params, row52_async_route_active
from .params import (
    MAX_SEEN_EXPERTS,
    MoEDebug,
    MoEParams,
    MoETunables,
    derive_moe_params,
    validate_moe_geometry,
)
from .reference import moe_reference
from .routing import (
    can_overlap_small_batch_route,
    route,
    route_finish_and_fetch,
    route_start_async,
)
from .rowbucket import experts_piped_ep_rb, rb_scratch

_SEEN_ROWS = MAX_SEEN_EXPERTS // 128


def _check_geom_e_slots(g_slots: Any) -> int:
    if g_slots is None:
        return 0
    if isinstance(g_slots, bool) or not isinstance(g_slots, int) or g_slots < 0:
        raise MegakernelConfigError(
            f"MoEModule geometry e_slots must be a non-negative int, got {g_slots!r}"
        )
    return int(g_slots)



U32 = jnp.uint32


def _check_fp4_dims(h: int, ir: int) -> None:
    for name, k in (("H", h), ("IR", ir)):
        if k % FP4_BLOCK:
            raise MegakernelConfigError(
                f"MoEModule fp4 experts need {name}={k} to be a multiple of "
                f"the scale block {FP4_BLOCK}"
            )

class MoEModule(Module):
    """Sparse + shared MoE module with dynamic `epool` streaming and `PIPE`."""

    name: str = "moe"
    reduction = "allreduce"
    input_norm: str | None = "post_norm"
    Tunables = MoETunables
    Debug = MoEDebug
    PARAM_NAMES = MOE_PARAM_NAMES
    GEOMETRY_FIELDS = MOE_GEOMETRY_FIELDS
    FIELD_ALIASES = MOE_FIELD_ALIASES
    OPTIONS = MOE_OPTIONS
    GEOMETRY_METHODS = MOE_GEOMETRY_METHODS

    def __init__(
        self,
        *,
        geometry: Any = None,
        prefix: str = "mlp",
        shared_gate: bool = True,
        moe_tp: bool | None = None,
        e_slots: int | None = None,
        weight_dtypes: Mapping[str, str] | None = None,
        split_copies: bool = False,
    ) -> None:
        """`split_copies`: the `e_slots - E / R` copy slots of other ranks' experts are
        separate operands (`e13x`, `e2x`, `esx`); the rank's own experts keep
        `[E / R, ...]` operands, so they can stay views of the model's weights. A
        construction attribute, not a binding option (default off: no change)."""
        self.split_copies = bool(split_copies)
        self._validate_options(
            {
                "shared_gate": shared_gate,
                "moe_tp": moe_tp,
                "e_slots": e_slots,
                "weight_dtypes": weight_dtypes,
            }
        )
        self.geometry = geometry
        self.prefix = prefix
        self.shared_gate = bool(shared_gate)
        self._explicit_moe_tp = None if moe_tp is None else bool(moe_tp)
        self._explicit_e_slots = None if e_slots is None else int(e_slots)
        g_slots_val = _check_geom_e_slots(
            None if geometry is None else getattr(geometry, "e_slots", None)
        )
        self.moe_tp = (
            self._explicit_moe_tp
            if self._explicit_moe_tp is not None
            else bool(getattr(geometry, "moe_tp", True))
        )
        self.e_slots = (
            self._explicit_e_slots
            if self._explicit_e_slots is not None
            else g_slots_val
        )
        self.weight_dtypes = normalize_weight_dtypes(
            weight_dtypes,
            MOE_WEIGHT_NAMES,
            "MoEModule",
            MegakernelConfigError,
            fp4_allowed=MOE_FP4_WEIGHT_NAMES,
        )
        if geometry is not None:
            self._check_option_consistency(geometry)
        opts: dict[str, Any] = {"shared_gate": self.shared_gate}
        if self._explicit_moe_tp is not None or not self.moe_tp:
            opts["moe_tp"] = self.moe_tp
        if self._explicit_e_slots is not None or self.e_slots != 0:
            opts["e_slots"] = self.e_slots
        if weight_dtypes is not None:
            opts["weight_dtypes"] = self.weight_dtypes
        self.options = FrozenDict(opts)

    def _check_option_consistency(self, g: Any) -> tuple[bool, int]:
        g_tp = getattr(g, "moe_tp", None)
        if (
            self._explicit_moe_tp is not None
            and g_tp is not None
            and bool(g_tp) != self._explicit_moe_tp
        ):
            raise MegakernelConfigError(
                f"MoEModule(moe_tp={self._explicit_moe_tp}) disagrees with "
                f"geometry moe_tp={g_tp}"
            )
        g_slots = getattr(g, "e_slots", None)
        g_slots_val = _check_geom_e_slots(g_slots)
        if (
            self._explicit_e_slots is not None
            and g_slots is not None
            and g_slots_val != self._explicit_e_slots
        ):
            raise MegakernelConfigError(
                f"MoEModule(e_slots={self._explicit_e_slots}) disagrees with "
                f"geometry e_slots={g_slots}"
            )
        moe_tp = (
            self._explicit_moe_tp
            if self._explicit_moe_tp is not None
            else (bool(g_tp) if g_tp is not None else self.moe_tp)
        )
        e_slots = (
            self._explicit_e_slots
            if self._explicit_e_slots is not None
            else (g_slots_val if g_slots is not None else self.e_slots)
        )
        return moe_tp, e_slots

    def _validated_dims(self, g: Any, ex: ExecSpec) -> tuple[bool, int, int, int, int]:
        moe_tp, e_slots = self._check_option_consistency(g)
        er, isr, ir, ew = validate_moe_geometry(
            E=int(g.E),
            R=ex.R,
            TOPK=int(g.TOPK),
            IS=int(g.IS),
            I=int(g.I),
            moe_tp=moe_tp,
            e_slots=e_slots,
        )
        return moe_tp, er, isr, ir, ew

    @classmethod
    def _validate_options(cls, options: Mapping[str, Any]) -> None:
        validate_moe_options(options)

    @classmethod
    def _resolve_binding(
        cls, binding: ModuleBinding, hf_config: Any
    ) -> ResolvedModuleGeometry:
        return resolve_moe_binding(
            cls, binding, super()._resolve_binding(binding, hf_config)
        )

    def extra_inputs(self, g: Any, ex: ExecSpec) -> list[ExtraInput]:
        """Routing inputs: `rbias` (HBM, `forced_routing`), `moe_rows`
        (SMEM `[B]` int32 row mask, `row_mask`), and `moe_valid_rows`
        (SMEM `[1]` int32 active token count, `skip_pad`)."""
        dbg: MoEDebug = self.debug_flags(ex)
        tt: MoETunables = self.tunables(ex)
        out = []
        if dbg.forced_routing:
            out.append(ExtraInput("rbias", "hbm"))
        if dbg.row_mask:
            out.append(ExtraInput("moe_rows", "smem", (ex.B,), I32))
        if tt.skip_pad:
            out.append(ExtraInput("moe_valid_rows", "smem", (1,), I32))
        return out

    def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
        moe_tp, er, isr, ir, ew = self._validated_dims(g, ex)
        layout_e = "stacked" if ex.stack_e else "per_layer"
        sh13_dt = FP8 if self.weight_dtypes["sh13"] == "fp8" else BF16
        sh2_dt = FP8 if self.weight_dtypes["sh2"] == "fp8" else BF16
        e_fp4 = self.weight_dtypes["e13"] == "fp4"
        e13_dt = FP8 if self.weight_dtypes["e13"] == "fp8" else BF16
        e2_dt = FP8 if self.weight_dtypes["e2"] == "fp8" else BF16
        if pool_alias.fp4_decode_experts():
            # VLLM_TPU_FP4_DECODE_EXPERTS (FP4MK): native float4 tiles with
            # per-channel `es`, requantized from fp8 at pack time.
            if e_fp4:
                raise MegakernelConfigError(
                    "MoEModule: VLLM_TPU_FP4_DECODE_EXPERTS (per-channel FP4MK) and "
                    "weight_dtypes e13/e2 = 'fp4' (block-128, QWEN4_EXP_MOE_FP4) "
                    "are two FP4 expert formats; enable one"
                )
            e13_dt = jnp.float4_e2m1fn
            e2_dt = jnp.float4_e2m1fn
        if e_fp4:
            _check_fp4_dims(g.H, ir)
            e13_dt = e2_dt = U32
        # fp4: uint32 carriers of 8 contraction rows each (WeightDecl.packed4).
        kp = FP4_PACK if e_fp4 else 1
        w_list = [
            WeightDecl("router", K=g.H, N=g.E, dtype=BF16, stream_ring="static"),
            WeightDecl("sh13", K=g.H, N=2 * isr, dtype=sh13_dt, stream_ring="static"),
            WeightDecl("sh2", K=isr, N=g.H, dtype=sh2_dt, stream_ring="static"),
            WeightDecl(
                "e13",
                K=g.H // kp,
                N=2 * ir,
                dtype=e13_dt,
                stream_ring="dynamic",
                layout=layout_e,
                lead_dims=(ew,),
                packed4=e_fp4,
            ),
            WeightDecl(
                "e2",
                K=ir // kp,
                N=g.H,
                dtype=e2_dt,
                stream_ring="dynamic",
                layout=layout_e,
                lead_dims=(ew,),
                packed4=e_fp4,
            ),
        ]
        if e_fp4:
            # One fp32 scale row per FP4_BLOCK contraction rows and output
            # column, fetched per expert like `es` (`es13` / `es2` slots).
            w_list += [
                WeightDecl(
                    "es13",
                    K=g.H // FP4_BLOCK,
                    N=2 * ir,
                    dtype=F32,
                    stream_ring="hbm",
                    lead_dims=(ew,),
                ),
                WeightDecl(
                    "es2",
                    K=ir // FP4_BLOCK,
                    N=g.H,
                    dtype=F32,
                    stream_ring="hbm",
                    lead_dims=(ew,),
                ),
            ]
        copies: list[WeightDecl] = []
        if self.split_copies and not moe_tp and ew > er:
            # `split_copies`: the copy slots' units / scales come from these
            # `[L, EW - ER, ...]` HBM operands (`ring._unit_start`).
            if (
                e_fp4
                or pool_alias.fp4_decode_experts()
                or self.weight_dtypes["e13"] != "fp8"
                or ex.stack_e
            ):
                raise MegakernelConfigError(
                    "MoEModule(split_copies=True) needs fp8 experts with per-expert "
                    "`es` scales, per-layer expert operands (no stack_e)"
                )
            x = ew - er
            copies = [
                WeightDecl(
                    "e13x",
                    K=g.H,
                    N=2 * ir,
                    dtype=e13_dt,
                    stream_ring="hbm",
                    lead_dims=(x,),
                ),
                WeightDecl(
                    "e2x", K=ir, N=g.H, dtype=e2_dt, stream_ring="hbm", lead_dims=(x,)
                ),
                WeightDecl(
                    "esx",
                    K=1,
                    N=2 * ir + g.H,
                    dtype=F32,
                    stream_ring="hbm",
                    lead_dims=(x,),
                ),
            ]
            for i in (3, 4):  # e13, e2: the rank's own E / R experts only
                w_list[i] = dataclasses.replace(w_list[i], lead_dims=(er,))
            ew = er
        if self.weight_dtypes["e13"] == "fp8":
            w_list.append(
                WeightDecl(
                    "es",
                    K=1,
                    N=2 * ir + g.H,
                    dtype=F32,
                    stream_ring="hbm",
                    lead_dims=(ew,),
                    fuse_from=("e13_s", "e2_s"),
                )
            )
        return w_list + copies

    def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
        moe_tp, er, isr, _, ew = self._validated_dims(g, ex)
        fields = [SmallField("post_norm", g.H)]
        if self.weight_dtypes["sh13"] == "fp8":
            fields.append(SmallField("sh13_s", 2 * isr))
        if self.weight_dtypes["sh2"] == "fp8":
            fields.append(SmallField("sh2_s", g.H))
        fields.append(SmallField("sh_gate", g.H))
        if not moe_tp and ew > er:
            fields.append(SmallField("ecopy", g.E))
        return fields

    def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
        _, _, isr, ir, _ = self._validated_dims(g, ex)
        return {"acc": max(g.H, g.E, 2 * isr, 2 * ir), "xb2": max(isr, ir)}

    def plan_params(self, g: Any, ex: ExecSpec, plan: Any) -> MoEParams:
        moe_tp, e_slots = self._check_option_consistency(g)
        return derive_moe_params(
            g,
            ex,
            plan,
            self.tunables(ex),
            self.debug_flags(ex),
            moe_tp=moe_tp,
            e_slots=e_slots,
            module_name=self.name,
            sh13_scaled=(self.weight_dtypes["sh13"] == "fp8"),
            sh2_scaled=(self.weight_dtypes["sh2"] == "fp8"),
            fp4=(self.weight_dtypes["e13"] == "fp4"),
            split_copies=self.split_copies,
        )

    def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> dict[str, Any]:
        mp: MoEParams = plan.module_params[self.name]
        nb_picks = round_up(ex.B * mp.TOPK, 128)
        wn_cols = 128 if mp.local_wn else mp.E
        need_seen = not (
            mp.small_batch_sparse
            and not mp.ECOPY
            and (
                mp.dedup_vec
                or (
                    row52_async_route_active(ex)
                    and kern_route_vec_params(ex, mp)
                )
            )
        )
        need_acc13 = mp.PIPE_EP and not (
            mp.small_batch_sparse
            and not mp.fp4
            and not mp.RB
            and mp.T13 == 2
            and mp.T2 == 1
        )
        scr: dict[str, Any] = {
            "wn": pltpu.VMEM((ex.MR, wn_cols), F32),
            "sg": pltpu.VMEM((ex.MB, 128), F32),
            "hitv": pltpu.VMEM((ex.MR, 128), I32),
            "hits": pltpu.SMEM((ex.MR, 128), I32),
            "elist": pltpu.SMEM((nb_picks,), I32),
            "misc_sem": pltpu.SemaphoreType.DMA(()),
            "st": pltpu.SMEM((1,), I32),
        }
        if need_seen:
            scr["seen"] = pltpu.SMEM((_SEEN_ROWS, 128), I32)
        if "es" in plan.hbm_weights:
            scr["es"] = pltpu.VMEM((mp.NSS, 1, 2 * mp.IR + mp.H), F32)
            scr["es_sem"] = pltpu.SemaphoreType.DMA((mp.NSS,))
        if mp.fp4:
            # Per-expert block scales, slot `i % NSS` like `es`; one semaphore
            # per slot covers both copies (`ring._es_start` / `es_wait`).
            scr["es13"] = pltpu.VMEM((mp.NSS, mp.H // FP4_BLOCK, 2 * mp.IR), F32)
            scr["es2"] = pltpu.VMEM((mp.NSS, mp.IR // FP4_BLOCK, mp.H), F32)
            scr["es_sem"] = pltpu.SemaphoreType.DMA((mp.NSS,))
        if need_acc13:
            scr["acc13"] = pltpu.VMEM((ex.MB, 2 * mp.IR), F32)
        if mp.RB:
            scr.update(rb_scratch(ex, mp))
        if mp.ECOPY:
            scr.update(
                {
                    "ecopy": pltpu.SMEM((2, 1, mp.E), F32),
                    "ec_sem": pltpu.SemaphoreType.DMA((2,)),
                    "wlist": pltpu.SMEM((nb_picks,), I32),
                    "cplist": pltpu.SMEM((nb_picks,), I32),
                    "cpchoice": pltpu.SMEM((nb_picks,), I32),
                    "rload": pltpu.SMEM((ex.R,), I32),
                }
            )
            if mp.ecopy_opt == 1:
                scr["ulist"] = pltpu.SMEM((nb_picks,), I32)
        if self.debug_flags(ex).forced_routing:
            scr["rb"] = pltpu.VMEM((2, ex.M, mp.E), F32)
            scr["rb_sem"] = pltpu.SemaphoreType.DMA((2,))
        return scr

    def prologue(self, ctx: Any) -> None:
        """Start async zeroing of `seen` and prefetch layer-0 `ecopy`/`rb` if active."""
        ex = ctx.ex
        mp: MoEParams = ctx.module_params(self.name)
        scr, W = ctx.scr, ctx.W
        if "seen" in scr:
            scr["hitv"][...] = jnp.zeros((ex.MR, 128), I32)
            pltpu.make_async_copy(
                scr["hitv"].at[pl.ds(0, _SEEN_ROWS)], scr["seen"], scr["misc_sem"]
            ).start()
        if mp.ECOPY:
            o_ec = ctx.stream.sp.lay["ecopy"][0]
            pltpu.make_async_copy(
                W["smalls"].at[0, :, pl.ds(o_ec, mp.E)],
                scr["ecopy"].at[0],
                scr["ec_sem"].at[0],
            ).start()
        if self.debug_flags(ex).forced_routing:
            pltpu.make_async_copy(
                ctx.extra["rbias"].at[0], scr["rb"].at[0], scr["rb_sem"].at[0]
            ).start()

    def init_buffers(self, ctx: Any) -> None:
        """Wait for initial `seen` zeroing DMA to complete."""
        scr = ctx.scr
        if "seen" in scr:
            pltpu.make_async_copy(
                scr["hitv"].at[pl.ds(0, _SEEN_ROWS)], scr["seen"], scr["misc_sem"]
            ).wait()

    def on_layer_start(self, ctx: Any, lyr: Any, slot: Any) -> None:
        """Double-buffer `ecopy` SMEM table alongside `smalls`."""
        mp: MoEParams = ctx.module_params(self.name)
        if not mp.ECOPY:
            return
        scr, W = ctx.scr, ctx.W
        o_ec = ctx.stream.sp.lay["ecopy"][0]
        pltpu.make_async_copy(
            W["smalls"].at[0, :, pl.ds(o_ec, mp.E)],
            scr["ecopy"].at[slot],
            scr["ec_sem"].at[slot],
        ).wait()

        @pl.when(lyr + 1 < ctx.stream.sp.L)
        def _():
            pltpu.make_async_copy(
                W["smalls"].at[lyr + 1, :, pl.ds(o_ec, mp.E)],
                scr["ecopy"].at[1 - slot],
                scr["ec_sem"].at[1 - slot],
            ).start()

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        ex = ctx.ex
        mp: MoEParams = ctx.module_params(self.name)
        m = MoEEmit.build(ctx, mp, self.debug_flags(ex))
        stream, scr, sc = m.stream, m.scr, m.sc
        MR, MB = ex.MR, ex.MB
        H, E, ISR = mp.H, mp.E, mp.ISR
        PIPE, PIPE_EP, LAZY_MOE = mp.PIPE, mp.PIPE_EP, mp.LAZY_MOE
        with stream.expert_stream(), stream.segment(lazy=LAZY_MOE):
            with sc("moe_router"):
                assert ctx.norm_x is not None, (
                    "MoEModule requires input_norm='post_norm' to populate ctx.norm_x"
                )
                x = ctx.norm_x
                logits = stream.dmatmul("router", scr["xb"], E)[0:MR]
                glog = jnp.sum(x * ctx.sm(slot, "sh_gate"), axis=-1, keepdims=True)
                sg_val = jax.nn.sigmoid(glog)
                if mp.skip_pad:
                    n_valid = jnp.clip(ctx.extra["moe_valid_rows"][0], 0, ex.B)
                    row_mb = lax.broadcasted_iota(I32, (MB, 1), 0)
                    sg_val = jnp.where(row_mb < n_valid, sg_val, 0.0)
                scr["sg"][...] = jnp.broadcast_to(sg_val, (MB, 128))
                mx = jnp.max(logits, axis=-1, keepdims=True)
                pexp = jnp.exp(logits - mx)
            if can_overlap_small_batch_route(m):
                with sc("moe_route"):
                    cp_route = route_start_async(m, l, pexp)
                with sc("moe_shared"):
                    g13 = stream.dmatmul("sh13", scr["xb"], 2 * ISR)
                    if mp.sh13_scaled:
                        g13 = g13 * ctx.sm(slot, "sh13_s")
                with sc("moe_route"):
                    n_hit = route_finish_and_fetch(m, l, cp_route)
                with sc("moe_shared"):
                    scr["xb2"][:, :ISR] = swiglu_bf16(g13, ISR).astype(BF16)
                    ysh = stream.dmatmul("sh2", scr["xb2"], H)
                    if mp.sh2_scaled:
                        ysh = ysh * ctx.sm(slot, "sh2_s")
                    scr["part"][...] = ysh * scr["sg"][:, 0:1]
            else:
                with sc("moe_route"):
                    n_hit = route(m, l, pexp)
                with sc("moe_shared"):
                    g13 = stream.dmatmul("sh13", scr["xb"], 2 * ISR)
                    if mp.sh13_scaled:
                        g13 = g13 * ctx.sm(slot, "sh13_s")
                    scr["xb2"][:, :ISR] = swiglu_bf16(g13, ISR).astype(BF16)
                    ysh = stream.dmatmul("sh2", scr["xb2"], H)
                    if mp.sh2_scaled:
                        ysh = ysh * ctx.sm(slot, "sh2_s")
                    scr["part"][...] = ysh * scr["sg"][:, 0:1]
            with sc("moe_experts"):
                if PIPE:
                    experts_piped(m, l, n_hit)
                elif PIPE_EP and mp.RB:
                    experts_piped_ep_rb(m, l, n_hit)
                elif PIPE_EP:
                    experts_piped_ep(m, l, n_hit)
                elif ar0s_supported(mp) and ctx.extra.get("_hxs_ar0s") is not None:
                    experts_ar0s(m, l, n_hit, ctx.extra["_hxs_ar0s"])
                else:
                    lax.fori_loop(0, n_hit, functools.partial(expert, m, l), 0)
        return scr["part"][...]

    def hf_params(self, prefix: str | None = None, g: Any = None) -> list[HFParamDecl]:
        geom = self._require_geometry(g)
        moe_tp, _ = self._check_option_consistency(geom)
        return moe_hf_params(
            self.prefix if prefix is None else prefix,
            geom,
            shared_gate=self.shared_gate,
            moe_tp=moe_tp,
            weight_dtypes=self.weight_dtypes,
        )

    def reference(
        self,
        params: Any,
        x: Any,
        state: Any = None,
        *,
        g: Any = None,
        ex: ExecSpec,
        layer_idx: int = 0,
        **kw: Any,
    ) -> tuple[jax.Array, Any]:
        del kw
        geom = self._require_geometry(g)
        moe_tp, _ = self._check_option_consistency(geom)
        return moe_reference(
            params,
            x,
            state,
            g=geom,
            ex=ex,
            layer_idx=layer_idx,
            moe_tp=moe_tp,
        )
