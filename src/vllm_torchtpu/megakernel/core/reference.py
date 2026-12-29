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
"""Composed multi-rank reference step along a resolved `Schedule`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp

from .decls import ModuleBinding
from .errors import MegakernelConfigError
from .exec_spec import ExecSpec
from .geometry import ModelGeometry
from .modules.gdn import GDNModule
from .modules.gqa import GQAModule
from .modules.gqa.decls import ROPE_TABLE_INPUT
from .modules.norm import NormModule
from .ops import BF16, F32, rmsnorm, round_bf16, round_up
from .pool.config import cache_exec
from .schedule import ModuleOrBinding, ResolvedSchedule
from .spec import ModelSpec, Module, SwitchSlot
from .validate import norm_zc_and_eps


def _make_ref_module(m: ModuleOrBinding | None, g: ModelGeometry) -> Module | None:
    if m is None or isinstance(m, Module):
        return m
    if not isinstance(m, ModuleBinding):
        raise MegakernelConfigError(f"Expected Module or ModuleBinding, got {m!r}")
    if issubclass(m.module_cls, NormModule):
        zc, eps_val = norm_zc_and_eps(m, None, g.eps)
        return m.module_cls(
            m.prefix,
            geometry=g,
            zero_centered=zc,
            eps=eps_val,
            param_name=m.options.get("param_name"),
        )
    opts = {k: v for k, v in m.options.items() if v is not None}
    return m.module_cls(geometry=g, prefix=m.prefix, **opts)


def _norm_weight(
    orig: ModuleOrBinding | None,
    mod: Module,
    logical_weights: Mapping[str, Any],
    fallback: str,
) -> Any:
    if not isinstance(mod, NormModule):
        return logical_weights[fallback]
    canon = mod.canonical_param_name(mod.prefix)
    key = (
        orig.rename.get(canon, canon)
        if isinstance(orig, ModuleBinding)
        else mod.renamed_param_name(mod.prefix)
    )
    if key != canon:
        return logical_weights[key]
    return logical_weights[key if key in logical_weights else fallback]


def _layer_norm_w(w: Any, lyr: int) -> Any:
    return w[0, lyr] if w.ndim == 3 else (w[lyr] if w.ndim == 2 else w)


def _final_norm_w(w: Any) -> Any:
    return w[0, 0] if w.ndim == 3 else (w[0] if w.ndim == 2 else w)


def _gqa_kw(
    mod: GQAModule,
    pos: Any,
    att_idx: int,
    lyr: int,
    paged_kv: bool,
    extra: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """`GQAModule.reference` keyword arguments for layer `lyr`."""
    kw: dict[str, Any] = {
        "pos": pos,
        "att_idx": att_idx,
        "layer_idx": lyr,
        "paged_kv": paged_kv,
    }
    if mod.rope_table:
        if extra is None or ROPE_TABLE_INPUT not in extra:
            raise MegakernelConfigError(
                f"GQAModule(rope_table=True) needs extra[{ROPE_TABLE_INPUT!r}]"
            )
        kw["rope_cs"] = extra[ROPE_TABLE_INPUT]
    return kw


def prepare_reference_step_state(
    logical_states: Mapping[str, Any],
    g: Any,
    ex: ExecSpec,
    *,
    pool_io: bool = False,
    include_gdn_defaults: bool = True,
) -> tuple[dict[str, Any], Any, Any, int, int, int, int]:
    """Prepare mutable `step_state` dict (including GDN `conv_out`/`rec_out`)."""
    R, B, T, NS = ex.R, ex.B, ex.T, ex.NS
    # Forward all logical state keys into `step_state` so custom module states
    # reach `Module.reference()` unmodified and survive in the returned dict.
    step_state: dict[str, Any] = dict(logical_states)
    CR, HR = round_up(3 * B, 8), round_up(3 + T, 8)
    vh = KD = VD = 0
    conv_in = rec_in = None
    has_gdn = "conv" in logical_states or "rec" in logical_states
    ngdn = (
        int(logical_states["conv"].shape[1])
        if "conv" in logical_states
        else (
            int(logical_states["rec"].shape[1])
            if "rec" in logical_states
            else (int(getattr(g, "NGDN", 0)) if include_gdn_defaults else 0)
        )
    )
    if ngdn > 0 and (has_gdn or include_gdn_defaults):
        lay_gdn = GDNModule.lin_in_layout(g, ex)
        vh, KD, VD, QKV = lay_gdn.vh, lay_gdn.KD, lay_gdn.VD, lay_gdn.QKV
        conv_in = logical_states.get(
            "conv", jnp.zeros((R, ngdn, NS, 3, QKV), dtype=F32)
        )
        if pool_io:
            conv_in = conv_in.astype(BF16).astype(F32)
        rec_in = logical_states.get(
            "rec", jnp.zeros((R, ngdn, NS, vh, KD, VD), dtype=BF16)
        ).reshape(R, ngdn, NS, vh, KD, VD)
        step_state["conv"], step_state["rec"] = conv_in, rec_in
        step_state["conv_out"] = jnp.zeros(
            (R, ngdn, CR, QKV) if T == 1 else (R, ngdn, NS, HR, QKV), dtype=F32
        )
        step_state["rec_out"] = jnp.zeros((R, ngdn, B * vh, KD, VD), dtype=BF16)
    return step_state, conv_in, rec_in, ngdn, vh, KD, VD


def finalize_reference_step_state(
    step_state: Mapping[str, Any],
    conv_in: Any,
    rec_in: Any,
    ngdn: int,
    vh: int,
    KD: int,
    VD: int,
    ex: ExecSpec,
    *,
    pool_io: bool = False,
) -> dict[str, Any]:
    """Finalize output state dict from `step_state` after reference execution."""
    R, T, NS = ex.R, ex.T, ex.NS
    HR = round_up(3 + T, 8)
    out_states: dict[str, Any] = {
        k: v
        for k, v in step_state.items()
        if k not in ("conv", "rec", "conv_out", "rec_out")
    }
    if ngdn > 0 and conv_in is not None and rec_in is not None:
        conv_out, rec_out = step_state["conv_out"], step_state["rec_out"]
        if pool_io:
            conv_out = conv_out.astype(BF16).astype(F32)
        if ex.VER:
            pad_spec = ((0, 0), (0, 0), (0, 0), (0, HR - conv_in.shape[-2]), (0, 0))
            conv_pad = (
                jnp.pad(conv_in, pad_spec)
                if conv_in.ndim == 5 and conv_in.shape[-2] < HR
                else conv_in
            )
            out_states["conv"] = conv_pad
            out_states["rec"] = rec_in.reshape(R, ngdn, NS * vh, KD, VD)
            out_states["conv_ckpt"], out_states["rec_ckpt"] = conv_out, rec_out
        else:
            out_states["conv"], out_states["rec"] = conv_out, rec_out
    return out_states


def composed_reference_step(
    sched: ResolvedSchedule,
    final_norm: ModuleOrBinding | None,
    g: ModelGeometry,
    ex: ExecSpec,
    pos: jax.Array,
    hidden: jax.Array,
    logical_weights: Mapping[str, Any],
    logical_states: Mapping[str, Any],
    *,
    paged_kv: bool | None = None,
    pool_io: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, Any]]:
    """Execute GQA/GDN + FFN module `reference()` along `sched`.

    `extra` holds the step's module extra inputs by name (`Module.extra_inputs`;
    one rank's value, e.g. the `rope_table` cos / sin).
    """
    B, L = ex.B, g.L
    use_paged_kv = cache_exec(ex).paged_kv if paged_kv is None else bool(paged_kv)
    step_state, conv_in, rec_in, ngdn, vh, KD, VD = prepare_reference_step_state(
        logical_states, g, ex, pool_io=pool_io, include_gdn_defaults=True
    )

    res = hidden[:B].astype(F32)
    for lyr in range(L):
        pre_mod = _make_ref_module(sched.pre_norm[lyr], g)
        if pre_mod is None:
            raise MegakernelConfigError(
                f"layer {lyr} slot 'pre_norm' is None (kernel requires pre_norm)"
            )
        pre_w = _norm_weight(sched.pre_norm[lyr], pre_mod, logical_weights, "in_norm")
        x_mix = pre_mod.reference(_layer_norm_w(pre_w, lyr), res, g=g)[0]
        mix_mod = _make_ref_module(sched.mixer[lyr], g)
        if mix_mod is None:
            raise MegakernelConfigError(f"Layer {lyr} has no mixer module")
        b_idx = sched.mixer_branch_indices[lyr]
        if isinstance(mix_mod, GQAModule):
            mix_kw = _gqa_kw(mix_mod, pos, b_idx, lyr, use_paged_kv, extra)
        elif isinstance(mix_mod, GDNModule):
            mix_kw = {"gdn_idx": b_idx, "layer_idx": lyr, "multi_layer": True}
        else:
            mix_kw = {"branch_idx": b_idx, "layer_idx": lyr, "pos": pos}
        mix_delta, step_state = mix_mod.reference(
            logical_weights, x_mix, step_state, g=g, ex=ex, **mix_kw
        )
        res = round_bf16(res + mix_delta)
        post_mod = _make_ref_module(sched.post_norm[lyr], g)
        if post_mod is None:
            raise MegakernelConfigError(
                f"layer {lyr} slot 'post_norm' is None (kernel requires post_norm)"
            )
        post_w = _norm_weight(
            sched.post_norm[lyr], post_mod, logical_weights, "post_norm"
        )
        x_ffn = post_mod.reference(_layer_norm_w(post_w, lyr), res, g=g)[0]
        ffn_mod = _make_ref_module(sched.ffn[lyr], g)
        if ffn_mod is None:
            raise MegakernelConfigError(f"Layer {lyr} has no ffn module")
        ffn_delta, step_state = ffn_mod.reference(
            logical_weights, x_ffn, step_state, g=g, ex=ex, layer_idx=lyr
        )
        res = round_bf16(res + ffn_delta)

    fn_mod = _make_ref_module(final_norm, g)
    if fn_mod is None or final_norm is None:
        raise MegakernelConfigError("final_norm is None (kernel requires final_norm)")
    fn_w = _norm_weight(final_norm, fn_mod, logical_weights, "final_norm")
    out_b = fn_mod.reference(_final_norm_w(fn_w), res, g=g, out_dtype=BF16)[0]
    out_states = finalize_reference_step_state(
        step_state, conv_in, rec_in, ngdn, vh, KD, VD, ex, pool_io=pool_io
    )
    return out_b, out_states


def spec_reference_step(
    spec: ModelSpec,
    g: Any,
    ex: ExecSpec,
    pos: jax.Array,
    hidden: jax.Array,
    logical_weights: Mapping[str, Any],
    logical_states: Mapping[str, Any],
    *,
    paged_kv: bool | None = None,
    pool_io: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> tuple[jax.Array, dict[str, Any]]:
    """Execute module `reference()` along `spec.layer_type.slots` (`extra` as in
    `composed_reference_step`)."""
    from .weights.spec_pack import switch_branch_for_layer

    B, L = ex.B, int(g.L)
    use_paged_kv = cache_exec(ex).paged_kv if paged_kv is None else bool(paged_kv)
    has_gdn = any(isinstance(m, GDNModule) for m in spec.all_modules())
    step_state, conv_in, rec_in, ngdn, vh, KD, VD = prepare_reference_step_state(
        logical_states, g, ex, pool_io=pool_io, include_gdn_defaults=has_gdn
    )
    res = hidden[:B].astype(F32)
    for lyr in range(L):
        for slot in spec.layer_type.slots:
            mod, b_idx = (
                switch_branch_for_layer(slot, lyr)
                if isinstance(slot, SwitchSlot)
                else (slot, lyr)
            )
            if mod.input_norm is not None:
                in_w_l = _layer_norm_w(logical_weights[mod.input_norm], lyr)
                x_in: Any = rmsnorm(
                    res,
                    in_w_l,
                    eps=float(g.eps),
                    zero_centered=bool(g.zero_centered_norm),
                ).astype(BF16)
            else:
                x_in = res
            if isinstance(mod, GQAModule):
                kw: dict[str, Any] = _gqa_kw(mod, pos, b_idx, lyr, use_paged_kv, extra)
            elif isinstance(mod, GDNModule):
                kw = {"gdn_idx": b_idx, "layer_idx": lyr, "multi_layer": True}
            else:
                kw = {"branch_idx": b_idx, "layer_idx": lyr, "pos": pos}
            sub_out, step_state = mod.reference(
                logical_weights, x_in, step_state, g=g, ex=ex, **kw
            )
            sub_arr = jnp.asarray(sub_out).astype(F32)
            res = round_bf16(res + sub_arr) if mod.reduction == "allreduce" else sub_arr
    fn_w_0 = _final_norm_w(logical_weights["final_norm"])
    out_b = rmsnorm(
        res,
        fn_w_0,
        eps=float(g.eps),
        zero_centered=bool(g.zero_centered_norm),
    ).astype(BF16)
    out_states = finalize_reference_step_state(
        step_state, conv_in, rec_in, ngdn, vh, KD, VD, ex, pool_io=pool_io
    )
    return out_b, out_states


__all__ = [
    "composed_reference_step",
    "finalize_reference_step_state",
    "prepare_reference_step_state",
    "spec_reference_step",
]
