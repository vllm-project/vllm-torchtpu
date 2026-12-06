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
"""Composable GatedDeltaNet (`GDNModule`) megakernel module."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from ...decls import (
    FrozenDict,
    HFParamDecl,
    ModuleBinding,
    RecurrentCacheDecl,
    ResolvedModuleGeometry,
    normalize_weight_dtypes,
)
from ...errors import MegakernelConfigError
from ...exec_spec import ExecSpec
from ...fused_io_hook import fused_io
from ...module import Module
from ...ops import BF16, F32, FP8, I32, round_up
from ...pool.config import cache_exec
from ...spec import SmallField, StateDecl, WeightDecl
from .conv import conv_step, gdn_in
from .decls import (
    GDN_FIELD_ALIASES,
    GDN_GEOMETRY_FIELDS,
    GDN_GEOMETRY_METHODS,
    GDN_OPTIONS,
    GDN_PARAM_NAMES,
    GDN_WEIGHT_NAMES,
    bind_gdn_module,
    gdn_cache_decl,
    gdn_hf_params,
    gdn_state_dtype,
    gdn_state_dtype_name,
    resolve_gdn_binding,
    validate_gdn_gate,
    validate_gdn_options,
)
from .params import (
    GDNLinInLayout,
    GDNParams,
    GDNTunables,
    derive_params,
    gdn_lin_in_layout,
)
from .recurrence import gdn_rec, gdn_rec_chunked
from .reference import gdn_reference
from .states import (
    conv_out_src,
    gdn_accept,
    gdn_init_logical_states,
    gdn_next_logical_states,
    gdn_pack_logical_states,
    gdn_unpack_kernel_states,
    rec_drain,
    rec_in,
)


def _geom_gate(geom: Any) -> Any:
    if geom is None:
        return None
    g_gate = getattr(geom, "gdn_gate", None)
    return g_gate if g_gate is not None else getattr(geom, "gate", None)


class GDNModule(Module):
    """GatedDeltaNet module supporting decode (`T=1`), verify (`T>1`), and `GCH`."""

    name = "gdn"
    reduction = "allreduce"
    input_norm: str | None = "in_norm"
    Tunables = GDNTunables
    PARAM_NAMES = GDN_PARAM_NAMES
    GEOMETRY_FIELDS = GDN_GEOMETRY_FIELDS
    FIELD_ALIASES = GDN_FIELD_ALIASES
    OPTIONS: ClassVar[dict[str, Any]] = GDN_OPTIONS
    GEOMETRY_METHODS = GDN_GEOMETRY_METHODS

    def __init__(
        self,
        pool_layout: Any = None,
        *,
        geometry: Any = None,
        prefix: str = "linear_attn",
        gate: str | None = None,
        weight_dtypes: Mapping[str, str] | None = None,
        state_dtype: str | None = None,
    ) -> None:
        self.pool_layout = pool_layout
        self.geometry = geometry
        self.prefix = prefix
        self._explicit_gate = None if gate is None else validate_gdn_gate(gate)
        g_gate = _geom_gate(geometry)
        self.gate = (
            self._explicit_gate
            if self._explicit_gate is not None
            else (validate_gdn_gate(g_gate) if g_gate is not None else "silu")
        )
        self.weight_dtypes = normalize_weight_dtypes(
            weight_dtypes, GDN_WEIGHT_NAMES, "GDNModule", MegakernelConfigError
        )
        opts: dict[str, Any] = {}
        if self._explicit_gate is not None or self.gate != "silu":
            opts["gate"] = self.gate
        if weight_dtypes is not None:
            opts["weight_dtypes"] = self.weight_dtypes
        # Recurrent state storage dtype ("bf16" default, or "f32").
        self.state_dtype = (
            None if state_dtype is None else gdn_state_dtype_name(state_dtype)
        )
        if self.state_dtype is not None:
            opts["state_dtype"] = self.state_dtype
        self._validate_options(opts)  # kept to match GQAModule
        self.options = FrozenDict(opts)

    @classmethod
    def _validate_options(cls, options: Mapping[str, Any]) -> None:
        validate_gdn_options(options)

    @classmethod
    def bind(cls, prefix: str = "", **hf_fields_or_options: Any) -> ModuleBinding:
        return bind_gdn_module(cls, prefix, **hf_fields_or_options)

    def _effective_gate(self, g: Any = None) -> str:
        if self._explicit_gate is not None:
            return self._explicit_gate
        g_gate = _geom_gate(g if g is not None else self.geometry)
        return validate_gdn_gate(g_gate) if g_gate is not None else self.gate

    def rec_dtype(self, g: Any = None) -> Any:
        """Recurrent state dtype (`pool_layout.rec_dtype` when bound)."""
        del g
        if self.pool_layout is not None:
            return self.pool_layout.rec_dtype
        return gdn_state_dtype(self.state_dtype)

    def conv_dtype(self, g: Any) -> Any:
        """Pooled conv window dtype (`pool_layout.conv_dtype` when bound)."""
        if self.pool_layout is not None:
            return self.pool_layout.conv_dtype
        return self.cache_decl(g).conv_dtype

    def with_cache_layout(self, layout: Any) -> GDNModule:
        """Return a shallow copy bound to `layout` when `pool_layout` differs."""
        if self.pool_layout is layout:
            return self
        cloned = copy.copy(self)
        cloned.pool_layout = layout
        return cloned

    @classmethod
    def _resolve_binding(
        cls, binding: ModuleBinding, hf_config: Any
    ) -> ResolvedModuleGeometry:
        return resolve_gdn_binding(
            cls, binding, super()._resolve_binding(binding, hf_config)
        )

    @classmethod
    def chunk_rows(cls, ex: ExecSpec) -> tuple[int, int]:
        """`(gdn_rows, gdn_bufs)` of the chunked state path for `ex`."""
        tt = ex.resolved_tiles.module(cls.name, GDNTunables)
        return tt.gdn_rows, tt.gdn_bufs

    @staticmethod
    def lin_in_layout(g: Any, ex_or_r: ExecSpec | int) -> GDNLinInLayout:
        """Return shared column offsets for `lin_in` (`[qkv | z | b | a]`)."""
        return gdn_lin_in_layout(g, ex_or_r)

    @staticmethod
    def accept(
        states: dict[str, Any],
        ckpts: dict[str, Any],
        acc: Any,
        *,
        T: int,
        vh: int,
        taps: int | None = None,
    ) -> dict[str, Any]:
        """Jittable on-device selection of post-verify GDN states from checkpoints."""
        return gdn_accept(states, ckpts, acc, T=T, vh=vh, taps=taps)

    def weights(self, g: Any, ex: ExecSpec) -> list[WeightDecl]:
        lay = self.lin_in_layout(g, ex)
        in_dt = FP8 if self.weight_dtypes["lin_in"] == "fp8" else BF16
        out_dt = FP8 if self.weight_dtypes["lin_out"] == "fp8" else BF16
        return [
            WeightDecl("lin_in", K=g.H, N=lay.NLI, dtype=in_dt, stream_ring="static"),
            WeightDecl("lin_out", K=lay.Z, N=g.H, dtype=out_dt, stream_ring="static"),
        ]

    def states(self, g: Any, ex: ExecSpec) -> list[StateDecl]:
        if cache_exec(ex).FUSED or cache_exec(ex).GPR:
            g_per_att = g.att_every - 1
            k_ckpt = cache_exec(ex).ckpt_k if cache_exec(ex).ckpt_k > 0 else ex.T
            ckpt_sh = (
                (ex.NS, k_ckpt)
                if cache_exec(ex).ckpt_2d
                else (g_per_att, ex.NS, k_ckpt)
            )
            roff_sh = (ex.NS,) if cache_exec(ex).roff_1d else (g_per_att, ex.NS)
            st = [
                StateDecl(
                    "ckpt_indices",
                    shape=ckpt_sh,
                    dtype=I32,
                    access="r",
                    per_layer=False,
                    memory_space="smem",
                ),
                StateDecl(
                    "read_offsets",
                    shape=roff_sh,
                    dtype=I32,
                    access="r",
                    per_layer=False,
                    memory_space="smem",
                ),
            ]
            if cache_exec(ex).act_mode == "ref":
                st.append(
                    StateDecl(
                        "active_seqs",
                        shape=(ex.NS,),
                        dtype=I32,
                        access="r",
                        per_layer=False,
                        memory_space="smem",
                    )
                )
            return st
        lay = self.lin_in_layout(g, ex)
        taps = self.cache_decl(g).conv_taps
        conv_shape = (
            (round_up(taps * ex.B, 8), lay.QKV)
            if ex.T == 1
            else (ex.NS, round_up(taps + ex.T, 8), lay.QKV)
        )
        return [
            StateDecl("conv", shape=conv_shape, dtype=F32, access="rw"),
            StateDecl(
                "rec",
                shape=(ex.NS * lay.vh, lay.KD, lay.VD),
                dtype=self.rec_dtype(g),
                access="rw",
            ),
        ]

    def outputs(self, g: Any, ex: ExecSpec) -> list[StateDecl]:
        if cache_exec(ex).FUSED:
            return []
        lay = self.lin_in_layout(g, ex)
        taps = self.cache_decl(g).conv_taps
        if ex.VER:
            conv_is_f32 = jnp.dtype(self.conv_dtype(g)) == jnp.dtype(F32)
            return [
                StateDecl(
                    "conv_ckpt",
                    shape=(ex.NS, round_up(taps + ex.T, 8), lay.QKV),
                    dtype=BF16 if (cache_exec(ex).GPR and not conv_is_f32) else F32,
                    access="w",
                ),
                StateDecl(
                    "rec_ckpt",
                    shape=(ex.B * lay.vh, lay.KD, lay.VD),
                    dtype=self.rec_dtype(g),
                    access="w",
                ),
            ]
        return [
            StateDecl(
                "conv", shape=(round_up(taps * ex.B, 8), lay.QKV), dtype=F32, access="w"
            ),
            StateDecl(
                "rec",
                shape=(ex.B * lay.vh, lay.KD, lay.VD),
                dtype=self.rec_dtype(g),
                access="w",
            ),
        ]

    def smalls(self, g: Any, ex: ExecSpec) -> list[SmallField]:
        lay = self.lin_in_layout(g, ex)
        fields = [SmallField("in_norm", g.H)]
        if self.weight_dtypes["lin_in"] == "fp8":
            fields.append(SmallField("in_s", lay.NLI))
        if self.weight_dtypes["lin_out"] == "fp8":
            fields.append(SmallField("out_s", g.H))
        fields.extend(
            [
                SmallField("conv", 4 * lay.QKV),
                SmallField("alog", 128),
                SmallField("dtb", 128),
                SmallField("gnorm", lay.VD),
            ]
        )
        return fields

    def shared_widths(self, g: Any, ex: ExecSpec) -> dict[str, int]:
        lay = self.lin_in_layout(g, ex)
        return {"acc": lay.NLI, "ybuf": lay.NLI, "xb2": lay.Z, "mix": lay.Z}

    def plan_params(self, g: Any, ex: ExecSpec, plan: Any) -> GDNParams:
        return derive_params(
            g,
            ex,
            plan,
            self.tunables(ex),
            self.name,
            gate=self._effective_gate(g),
            in_scaled=(self.weight_dtypes["lin_in"] == "fp8"),
            out_scaled=(self.weight_dtypes["lin_out"] == "fp8"),
            rec_dtype=self.rec_dtype(g),
        )

    def scratch(self, g: Any, ex: ExecSpec, plan: Any) -> dict[str, Any]:
        gp: GDNParams = plan.module_params[self.name]
        if cache_exec(ex).FUSED:
            return fused_io().gdn_fused_scratch(ex, gp, plan)
        scr: dict[str, Any] = {
            "recb": (
                pltpu.VMEM((gp.NRB, gp.CBV, gp.KD, gp.VD), gp.rec_dtype)
                if gp.GCH
                else pltpu.VMEM((ex.B * gp.vh, gp.KD, gp.VD), gp.rec_dtype)
            ),
            "sbuf": pltpu.VMEM((gp.vh, gp.KD, gp.VD), F32),
            "convb": pltpu.VMEM(
                (ex.NS, gp.HR, gp.QKV) if ex.VER else (gp.CR, gp.QKV), F32
            ),
            "st_sem": pltpu.SemaphoreType.DMA((4,)),
        }
        if ex.VER and not gp.GCH:
            scr.update(
                {
                    "ub": pltpu.VMEM((ex.NS, round_up(ex.T, 8), gp.QKV), F32),
                    "rin_sem": pltpu.SemaphoreType.DMA((ex.NS,)),
                }
            )
        if gp.GCH:
            scr["rec_sem"] = pltpu.SemaphoreType.DMA((2, gp.NRB))
            if gp.GPR:
                scr["gpr_rec"] = pltpu.VMEM(
                    (
                        gp.NRB,
                        gp.CB // ex.T,
                        gp.REC_PAGES,
                        *gp.pool_layout.kv_page_shape,
                    ),
                    FP8,
                )
                scr["gpr_conv"] = pltpu.VMEM(
                    (ex.NS, gp.GCONV_ROWS, *gp.pool_layout.kv_page_shape[2:]), FP8
                )
                if not gp.conv_is_f32:
                    scr["convb16"] = pltpu.VMEM((ex.NS, gp.HR, gp.QKV), BF16)
        return scr

    def init_buffers(self, ctx: Any) -> None:
        if not cache_exec(ctx.ex).FUSED:
            return
        fused_io().gdn_fused_init_buffers(ctx, ctx.module_params(self.name))

    def emit(self, ctx: Any, l: Any, slot: Any) -> Any:  # noqa: E741
        ex = ctx.ex
        gp: GDNParams = ctx.module_params(self.name)
        o = ctx.stream.sp.module_ord(l, self.name)
        if cache_exec(ex).FUSED:
            return fused_io().gdn_fused_emit(ctx, gp, o, slot)
        scr, O, skip, sc, stream = ctx.scr, ctx.O, ctx.skip, ctx.sc, ctx.stream  # noqa: E741
        Z, H, GCH = gp.Z, gp.H, gp.GCH
        rec_out_key = "rec_ckpt" if ex.VER else "rec"
        recb, sem = scr["recb"], scr["st_sem"]
        with stream.segment(lazy=False):
            ybuf = gdn_in(ctx, gp, o, slot)
            u = conv_step(ctx, gp, o, slot, ybuf)
            if GCH:
                with sc("gdn_rec"):
                    gdn_rec_chunked(ctx, gp, o, slot)
            else:
                if "gdn_state" not in skip:
                    with sc("gdn_rec_wait"):
                        for d in rec_in(ctx, gp, o):
                            d.wait()
                if "gdn" not in skip:
                    with sc("gdn_rec"):
                        gdn_rec(ctx, gp, u, ybuf, slot)
            with sc("gdn_out"):
                if not GCH and "gdn_state" not in skip:
                    pltpu.make_async_copy(recb, O[rec_out_key].at[o], sem.at[3]).start()
                scr["xb2"][:, :Z] = scr["mix"][:, :Z].astype(BF16)
                yo = stream.dmatmul("lin_out", scr["xb2"], H)
                return yo * ctx.sm(slot, "out_s") if gp.out_scaled else yo

    def epilogue(self, ctx: Any) -> None:
        gp: GDNParams = ctx.module_params(self.name)
        if cache_exec(ctx.ex).FUSED:
            fused_io().gdn_fused_epilogue(ctx, gp)
            return
        if gp.NGDN > 0 and "gdn_state" not in ctx.skip:
            conv_out_key = "conv_ckpt" if ctx.ex.VER else "conv"
            rec_out_key = "rec_ckpt" if ctx.ex.VER else "rec"
            o_last = gp.NGDN - 1
            pltpu.make_async_copy(
                conv_out_src(ctx, gp),
                ctx.O[conv_out_key].at[o_last],
                ctx.scr["st_sem"].at[2],
            ).wait()
            if gp.GCH:
                rec_drain(ctx, gp, o_last)
            else:
                pltpu.make_async_copy(
                    ctx.scr["recb"],
                    ctx.O[rec_out_key].at[o_last],
                    ctx.scr["st_sem"].at[3],
                ).wait()

    def host_update_states(
        self,
        g: Any,
        ex: ExecSpec,
        pos: Any,
        states: dict[str, Any],
        raw_outputs: dict[str, Any],
    ) -> dict[str, Any]:
        if cache_exec(ex).FUSED:
            return {}
        if ex.VER:
            return {
                "conv_ckpt": raw_outputs["conv_ckpt"],
                "rec_ckpt": raw_outputs["rec_ckpt"],
            }
        return {"conv": raw_outputs["conv"], "rec": raw_outputs["rec"]}

    def hf_params(self, prefix: str | None = None, g: Any = None) -> list[HFParamDecl]:
        geom = self._require_geometry(g)
        return gdn_hf_params(
            self.prefix if prefix is None else prefix,
            geom,
            weight_dtypes=self.weight_dtypes,
        )

    def cache_decl(self, g: Any = None) -> RecurrentCacheDecl:
        return gdn_cache_decl(self._require_geometry(g), self.state_dtype)

    def init_logical_states(
        self, key: Any, g: Any, ex: ExecSpec, n_layers: int
    ) -> dict[str, Any]:
        geom = self._require_geometry(g)
        return gdn_init_logical_states(
            key,
            geom,
            ex,
            n_layers,
            conv_taps=self.cache_decl(geom).conv_taps,
            rec_dtype=self.rec_dtype(geom),
        )

    def pack_logical_states(
        self, logical_states: Any, g: Any, ex: ExecSpec
    ) -> dict[str, Any]:
        geom = self._require_geometry(g)
        return gdn_pack_logical_states(
            logical_states,
            geom,
            ex,
            conv_taps=self.cache_decl(geom).conv_taps,
            rec_dtype=self.rec_dtype(geom),
        )

    def unpack_kernel_states(
        self, raw_states: Any, g: Any, ex: ExecSpec
    ) -> dict[str, Any]:
        geom = self._require_geometry(g)
        return gdn_unpack_kernel_states(
            raw_states, geom, ex, conv_taps=self.cache_decl(geom).conv_taps
        )

    def next_logical_states(
        self, out_states: Any, g: Any, ex: ExecSpec
    ) -> dict[str, Any]:
        geom = self._require_geometry(g)
        return gdn_next_logical_states(
            out_states, geom, ex, conv_taps=self.cache_decl(geom).conv_taps
        )

    def reference(
        self, params: Any, x: Any, state: Any = None, *, g: Any = None, **kw: Any
    ) -> tuple[jax.Array, dict[str, Any]]:
        assert state is not None, (
            "GDNModule.reference requires `state` with 'conv'/'rec'"
        )
        geom = self._require_geometry(g)
        kw.setdefault("gate", self._effective_gate(geom))
        kw.setdefault("rec_dtype", self.rec_dtype(geom))
        return gdn_reference(params, x, state, g=geom, **kw)
