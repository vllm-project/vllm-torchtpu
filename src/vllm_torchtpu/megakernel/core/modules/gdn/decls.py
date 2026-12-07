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
"""`GDNModule` geometry, parameter, and recurrent-cache declarations."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from ...decls import (
    REQUIRED,
    HFParamDecl,
    ModuleBinding,
    ParamInit,
    ParamTransform,
    RecurrentCacheDecl,
    ResolvedModuleGeometry,
    VLLMAlias,
    apply_decl_overrides,
    normalize_weight_dtypes,
)
from ...errors import MegakernelConfigError
from ...module import Module
from ...ops import BF16, F32, FP8
from .gate import GDN_GATE_ACTS as GDN_GATE_ACTS
from .gate import validate_gdn_gate as _validate_gdn_gate
from .params import gdn_lin_in_layout

GDN_WEIGHT_NAMES: tuple[str, ...] = ("lin_in", "lin_out")

GDN_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "lin_q",
        "lin_q_s",
        "lin_k",
        "lin_k_s",
        "lin_v",
        "lin_v_s",
        "lin_z",
        "lin_z_s",
        "lin_b",
        "lin_b_s",
        "lin_a",
        "lin_a_s",
        "lin_out",
        "lin_out_s",
        "conv",
        "alog",
        "dtb",
        "gnorm",
    }
)

GDN_GEOMETRY_FIELDS: dict[str, tuple[str, Any]] = {
    "hidden": ("hidden_size", REQUIRED),
    "k_heads": ("linear_num_key_heads", REQUIRED),
    "v_heads": ("linear_num_value_heads", REQUIRED),
    "k_dim": ("linear_key_head_dim", 128),
    "v_dim": ("linear_value_head_dim", 128),
    "conv_kernel": ("linear_conv_kernel_dim", 4),
    "eps": ("rms_norm_eps", 1e-6),
    "gdn_l2_eps": ("gdn_l2_eps", 1e-6),
    "gate": ("gdn_gate", "silu"),
}

GDN_FIELD_ALIASES: dict[str, str] = {
    "H": "hidden",
    "hidden_size": "hidden",
    "KH": "k_heads",
    "linear_num_key_heads": "k_heads",
    "VH": "v_heads",
    "linear_num_value_heads": "v_heads",
    "KD": "k_dim",
    "linear_key_head_dim": "k_dim",
    "VD": "v_dim",
    "linear_value_head_dim": "v_dim",
    "linear_conv_kernel_dim": "conv_kernel",
    "rms_norm_eps": "eps",
    "gdn_gate": "gate",
    "linear_gate_act": "gate",
    "linear_attn_gate_act": "gate",
}

GDN_OPTIONS: dict[str, Any] = {"gate": None, "weight_dtypes": None, "state_dtype": None}

# Recurrent state storage dtypes `GDNModule(state_dtype=...)` accepts. The
# update always runs in f32; "f32" also keeps the stored state in f32 (vLLM's
# `mamba_ssm_cache_dtype="float32"`), "bf16" rounds it on every store.
GDN_STATE_DTYPES: dict[str, Any] = {
    "bf16": BF16,
    "bfloat16": BF16,
    "f32": F32,
    "fp32": F32,
    "float32": F32,
}


def gdn_state_dtype(state_dtype: Any) -> Any:
    """`GDN_STATE_DTYPES` entry for `state_dtype` (`None` = bf16)."""
    if state_dtype is None:
        return BF16
    key = str(state_dtype).strip().lower()
    if key not in GDN_STATE_DTYPES:
        raise MegakernelConfigError(
            f"GDNModule state_dtype must be one of {sorted(GDN_STATE_DTYPES)}, "
            f"got {state_dtype!r}"
        )
    return GDN_STATE_DTYPES[key]


def gdn_state_dtype_name(state_dtype: Any) -> str:
    """Canonical option value (`"bf16"` / `"f32"`) for `state_dtype`."""
    return "f32" if gdn_state_dtype(state_dtype) == F32 else "bf16"


GDN_GEOMETRY_METHODS: dict[str, Any] = {
    "kh": lambda g, R: gdn_lin_in_layout(g, R).kh,
    "vh": lambda g, R: gdn_lin_in_layout(g, R).vh,
    "QKV": lambda g, R: gdn_lin_in_layout(g, R).QKV,
    "Z": lambda g, R: gdn_lin_in_layout(g, R).Z,
    "BA": lambda g, R: gdn_lin_in_layout(g, R).BA,
    "NLI": lambda g, R: gdn_lin_in_layout(g, R).NLI,
}


def _check_conv_kernel(conv_kernel: int) -> int:
    if conv_kernel != 4:
        raise MegakernelConfigError(
            "GDNModule requires conv_kernel == 4 (3-tap causal conv window), "
            f"got conv_kernel={conv_kernel}"
        )
    return conv_kernel


def validate_gdn_gate(gate: Any) -> str:
    return _validate_gdn_gate(gate, MegakernelConfigError)


def validate_gdn_options(options: Mapping[str, Any]) -> None:
    gate = options.get("gate")
    if gate is not None:
        validate_gdn_gate(gate)
    if options.get("state_dtype") is not None:
        gdn_state_dtype(options["state_dtype"])
    normalize_weight_dtypes(
        options.get("weight_dtypes"),
        GDN_WEIGHT_NAMES,
        "GDNModule",
        MegakernelConfigError,
    )


def bind_gdn_module(
    cls: Any, prefix: str = "", **hf_fields_or_options: Any
) -> ModuleBinding:
    """Bind a GDN module class, routing literal `gate=` to `options['gate']`."""
    kw = dict(hf_fields_or_options)
    for k in ("gate", "gdn_gate", "linear_gate_act", "linear_attn_gate_act"):
        if k in kw and not (
            isinstance(kw[k], tuple) and len(kw[k]) == 2 and isinstance(kw[k][0], str)
        ):
            gate_lit = validate_gdn_gate(kw.pop(k))
            b = Module.bind.__func__(cls, prefix, **kw)
            return dataclasses.replace(b, options={**b.options, "gate": gate_lit})
    return Module.bind.__func__(cls, prefix, **kw)


def resolve_gdn_binding(
    cls: Any, binding: ModuleBinding, resolved: ResolvedModuleGeometry
) -> ResolvedModuleGeometry:
    vals = dict(resolved.values)
    opts = {k: v for k, v in binding.options.items() if v is not None}
    conv_k = _check_conv_kernel(int(vals.get("conv_kernel", 4)))
    opt_gate = opts.get("gate")
    if (
        opt_gate is not None
        and "gate" not in binding.explicit_fields
        and "gdn_gate" not in binding.explicit_fields
    ):
        raw_gate = opt_gate
    else:
        raw_gate = vals.get("gate", vals.get("gdn_gate", opt_gate or "silu"))
    gate = validate_gdn_gate(raw_gate)
    if gate != "silu" or "gate" in opts:
        opts["gate"] = gate
    if "weight_dtypes" in opts:
        opts["weight_dtypes"] = normalize_weight_dtypes(
            opts["weight_dtypes"], GDN_WEIGHT_NAMES, "GDNModule", MegakernelConfigError
        )
    if "state_dtype" in opts:
        opts["state_dtype"] = gdn_state_dtype_name(opts["state_dtype"])
    vals.update(
        {
            "H": int(vals["hidden"]),
            "KH": int(vals["k_heads"]),
            "VH": int(vals["v_heads"]),
            "KD": int(vals["k_dim"]),
            "VD": int(vals["v_dim"]),
            "conv_kernel": conv_k,
            "conv_taps": conv_k - 1,
            "eps": float(vals["eps"]),
            "gdn_l2_eps": float(vals["gdn_l2_eps"]),
            "gate": gate,
            "gdn_gate": gate,
        }
    )
    return ResolvedModuleGeometry(
        cls, binding.prefix, vals, opts, binding.rename, binding.transforms
    )


def gdn_hf_params(
    prefix: str,
    geom: Any,
    *,
    weight_dtypes: Mapping[str, str] | None = None,
) -> list[HFParamDecl]:
    """Return canonical (unfused) HF parameter declarations for `GDNModule`."""
    conv_kernel = _check_conv_kernel(int(getattr(geom, "conv_kernel", 4)))
    p = f"{prefix}." if prefix else ""
    H, KH, VH = int(geom.H), int(geom.KH), int(geom.VH)
    KD, VD = int(geom.KD), int(geom.VD)
    kq_dim, v_dim = KH * KD, VH * VD
    qkv_full = 2 * kq_dim + v_dim
    lay = gdn_lin_in_layout(geom, 1)
    b_slot_width = lay.A_OFF - lay.BA
    a_slot_width = lay.NLI - lay.A_OFF
    rename = geom.rename if isinstance(geom, ResolvedModuleGeometry) else {}
    raw_wd = (
        weight_dtypes
        if weight_dtypes is not None
        else (
            geom.options.get("weight_dtypes")
            if isinstance(geom, ResolvedModuleGeometry)
            else None
        )
    )
    w_dt = normalize_weight_dtypes(
        raw_wd, GDN_WEIGHT_NAMES, "GDNModule", MegakernelConfigError
    )
    in_fp8 = w_dt["lin_in"] == "fp8"
    out_fp8 = w_dt["lin_out"] == "fp8"
    in_dt = FP8 if in_fp8 else BF16
    out_dt = FP8 if out_fp8 else BF16

    def _n(canon: str) -> str:
        return rename.get(canon, canon)

    qkv_hf = f"{p}in_proj_qkv.weight"
    qkv_s_hf = f"{p}in_proj_qkv.weight_scale_inv"

    def _qkv_slice(
        canon: str,
        order: int,
        out_dim: int,
        sl: tuple[int, int],
        aliases: tuple[VLLMAlias, ...] = (),
    ) -> list[HFParamDecl]:
        w_n, s_n = _n(canon), _n(f"{canon}_s")
        out = [
            HFParamDecl(
                name=w_n,
                hf_name=qkv_hf,
                shape=(H, out_dim),
                hf_shape=(qkv_full, H),
                dtype=in_dt,
                transform=ParamTransform(
                    fuse_into="lin_in",
                    fuse_order=order,
                    fuse_axis=-1,
                    split_from=qkv_hf,
                    split_slice=sl,
                    transpose=(1, 0),
                    quantize="fp8" if in_fp8 else None,
                    shard_axis=-1,
                ),
                vllm_aliases=aliases,
            ),
        ]
        if in_fp8:
            out.append(
                HFParamDecl(
                    name=s_n,
                    hf_name=qkv_s_hf,
                    shape=(out_dim,),
                    hf_shape=(qkv_full,),
                    dtype=F32,
                    transform=ParamTransform(
                        fuse_into="lin_in_s",
                        fuse_order=order,
                        fuse_axis=-1,
                        split_from=qkv_s_hf,
                        split_slice=sl,
                        scale_for=w_n,
                        shard_axis=-1,
                        small_field="in_s",
                    ),
                )
            )
        return out

    def _ba_pair(
        canon: str,
        hf_stem: str,
        order: int,
        slot_w: int,
        aliases: tuple[VLLMAlias, ...] = (),
    ) -> list[HFParamDecl]:
        w_n, s_n = _n(canon), _n(f"{canon}_s")
        out = [
            HFParamDecl(
                name=w_n,
                hf_name=f"{p}{hf_stem}.weight",
                shape=(H, VH),
                hf_shape=(VH, H),
                dtype=in_dt,
                transform=ParamTransform(
                    fuse_into="lin_in",
                    fuse_order=order,
                    fuse_axis=-1,
                    transpose=(1, 0),
                    pad=((0, 0), (0, slot_w)),
                    quantize="per_channel_fp8" if in_fp8 else None,
                    shard_axis=-1,
                ),
                vllm_aliases=aliases,
            ),
        ]
        if in_fp8:
            out.append(
                HFParamDecl(
                    name=s_n,
                    hf_name=f"{p}{hf_stem}.weight_scale_inv",
                    shape=(VH,),
                    hf_shape=(VH,),
                    dtype=F32,
                    transform=ParamTransform(
                        fuse_into="lin_in_s",
                        fuse_order=order,
                        fuse_axis=-1,
                        pad=((0, slot_w),),
                        scale_for=w_n,
                        shard_axis=-1,
                        small_field="in_s",
                    ),
                )
            )
        return out

    qkvz_alias = (
        VLLMAlias(
            source=f"{p}in_proj_qkvz",
            targets=(_n("lin_q"), _n("lin_k"), _n("lin_v"), _n("lin_z")),
            scale_targets=(
                (_n("lin_q_s"), _n("lin_k_s"), _n("lin_v_s"), _n("lin_z_s"))
                if in_fp8
                else ()
            ),
            scale_source=f"{p}in_proj_qkvz.weight_scale",
            shard_axis=-1,
            already_sharded=True,
            already_fp8=True,
            flipped=True,
        ),
    )
    ba_alias = (
        VLLMAlias(
            source=f"{p}in_proj_ba",
            targets=(_n("lin_b"), _n("lin_a")),
            scale_targets=(_n("lin_b_s"), _n("lin_a_s")) if in_fp8 else (),
            shard_axis=-1,
            already_sharded=True,
            already_fp8=False,
            flipped=False,
        ),
    )

    def _vec1d(
        canon: str, hf_stem: str, dim: int, shard: int | None, init: ParamInit
    ) -> HFParamDecl:
        n = _n(canon)
        return HFParamDecl(
            name=n,
            hf_name=f"{p}{hf_stem}",
            shape=(dim,),
            hf_shape=(dim,),
            dtype=F32,
            transform=ParamTransform(
                shard_axis=shard, replicate_ranks=(shard is None), small_field=canon
            ),
            vllm_aliases=(
                VLLMAlias(
                    source=f"{p}{hf_stem}",
                    targets=(n,),
                    shard_axis=shard,
                    already_sharded=(shard is not None),
                    already_fp8=False,
                    flipped=False,
                ),
            ),
            init=init,
        )

    decls = [
        *_qkv_slice("lin_q", 0, kq_dim, (0, kq_dim), qkvz_alias),
        *_qkv_slice("lin_k", 1, kq_dim, (kq_dim, 2 * kq_dim)),
        *_qkv_slice("lin_v", 2, v_dim, (2 * kq_dim, qkv_full)),
        HFParamDecl(
            name=_n("lin_z"),
            hf_name=f"{p}in_proj_z.weight",
            shape=(H, v_dim),
            hf_shape=(v_dim, H),
            dtype=in_dt,
            transform=ParamTransform(
                fuse_into="lin_in",
                fuse_order=3,
                fuse_axis=-1,
                transpose=(1, 0),
                quantize="fp8" if in_fp8 else None,
                shard_axis=-1,
            ),
        ),
    ]
    if in_fp8:
        decls.append(
            HFParamDecl(
                name=_n("lin_z_s"),
                hf_name=f"{p}in_proj_z.weight_scale_inv",
                shape=(v_dim,),
                hf_shape=(v_dim,),
                dtype=F32,
                transform=ParamTransform(
                    fuse_into="lin_in_s",
                    fuse_order=3,
                    fuse_axis=-1,
                    scale_for=_n("lin_z"),
                    shard_axis=-1,
                    small_field="in_s",
                ),
            )
        )
    decls.extend(
        [
            *_ba_pair("lin_b", "in_proj_b", 4, b_slot_width, ba_alias),
            *_ba_pair("lin_a", "in_proj_a", 5, a_slot_width),
            HFParamDecl(
                name=_n("lin_out"),
                hf_name=f"{p}out_proj.weight",
                shape=(v_dim, H),
                hf_shape=(H, v_dim),
                dtype=out_dt,
                transform=ParamTransform(
                    transpose=(1, 0),
                    quantize="fp8" if out_fp8 else None,
                    shard_axis=0,
                ),
                vllm_aliases=(
                    VLLMAlias(
                        source=f"{p}out_proj",
                        targets=(_n("lin_out"),),
                        scale_targets=(_n("lin_out_s"),) if out_fp8 else (),
                        scale_source=f"{p}out_proj.weight_scale",
                        shard_axis=0,
                        already_sharded=True,
                        already_fp8=True,
                        flipped=True,
                    ),
                ),
            ),
        ]
    )
    if out_fp8:
        decls.append(
            HFParamDecl(
                name=_n("lin_out_s"),
                hf_name=f"{p}out_proj.weight_scale_inv",
                shape=(H,),
                hf_shape=(H,),
                dtype=F32,
                transform=ParamTransform(
                    scale_for=_n("lin_out"),
                    shard_axis=None,
                    replicate_ranks=True,
                    small_field="out_s",
                ),
            )
        )
    decls.extend(
        [
            HFParamDecl(
                name=_n("conv"),
                hf_name=f"{p}conv1d.weight",
                shape=(conv_kernel, qkv_full),
                hf_shape=(qkv_full, 1, conv_kernel),
                dtype=F32,
                transform=ParamTransform(
                    shard_axis=-1,
                    channel_splits=(kq_dim, kq_dim, v_dim),
                    flatten_tail=True,
                    small_field="conv",
                ),
                vllm_aliases=(
                    VLLMAlias(
                        source=f"{p}conv1d.weight",
                        targets=(_n("conv"),),
                        shard_axis=-1,
                        already_sharded=True,
                        already_fp8=False,
                        flipped=False,
                    ),
                ),
            ),
            _vec1d("alog", "A_log", VH, 0, ParamInit(mean=-1.0, std=0.1)),
            _vec1d("dtb", "dt_bias", VH, 0, ParamInit(mean=0.0, std=0.1)),
            _vec1d("gnorm", "norm.weight", VD, None, ParamInit(mean=1.0, std=0.05)),
        ]
    )
    return apply_decl_overrides(decls, geom)


def gdn_cache_decl(geom: Any, state_dtype: Any = None) -> RecurrentCacheDecl:
    """Return the `RecurrentCacheDecl` describing one GDN layer's slot geometry
    (`state_dtype`: the recurrent state dtype, `None` = bf16)."""
    conv_k = _check_conv_kernel(int(getattr(geom, "conv_kernel", 4)))
    taps = int(getattr(geom, "conv_taps", conv_k - 1))
    kh, vh, kd, vd = int(geom.KH), int(geom.VH), int(geom.KD), int(geom.VD)
    rec_dt = gdn_state_dtype(state_dtype)
    return RecurrentCacheDecl(kh, vh, kd, vd, rec_dt, None, taps, BF16, None)
