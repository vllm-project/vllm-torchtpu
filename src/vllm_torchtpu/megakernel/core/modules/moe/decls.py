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
"""`MoEModule` geometry and parameter declarations (`moe_hf_params`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...decls import (
    REQUIRED,
    HFParamDecl,
    ModuleBinding,
    ParamInit,
    ParamTransform,
    ResolvedModuleGeometry,
    VLLMAlias,
    apply_decl_overrides,
    normalize_weight_dtypes,
)
from ...errors import MegakernelConfigError
from ...ops import BF16, F32, FP8
from .params import validate_moe_geometry

MOE_WEIGHT_NAMES: tuple[str, ...] = ("sh13", "sh2", "e13", "e2")
# Routed experts may also be block-128 scaled float4_e2m1fn ("fp4").
MOE_FP4_WEIGHT_NAMES: tuple[str, ...] = ("e13", "e2")

MOE_PARAM_NAMES: frozenset[str] = frozenset(
    {
        "router",
        "sh_gate",
        "sh_gate_proj",
        "sh_gate_proj_s",
        "sh_up_proj",
        "sh_up_proj_s",
        "sh2",
        "sh2_s",
        "e_gate_proj",
        "e_gate_proj_s",
        "e_up_proj",
        "e_up_proj_s",
        "e2",
        "e2_s",
    }
)

MOE_GEOMETRY_FIELDS: dict[str, tuple[str, Any]] = {
    "hidden": ("hidden_size", REQUIRED),
    "experts": ("num_experts", REQUIRED),
    "top_k": ("num_experts_per_tok", REQUIRED),
    "inter": ("moe_intermediate_size", REQUIRED),
    "shared_inter": ("shared_expert_intermediate_size", REQUIRED),
    "eps": ("rms_norm_eps", 1e-6),
}

MOE_FIELD_ALIASES: dict[str, str] = {
    "H": "hidden",
    "hidden_size": "hidden",
    "E": "experts",
    "num_experts": "experts",
    "TOPK": "top_k",
    "num_experts_per_tok": "top_k",
    "I": "inter",
    "moe_intermediate_size": "inter",
    "IS": "shared_inter",
    "shared_expert_intermediate_size": "shared_inter",
    "rms_norm_eps": "eps",
}

MOE_OPTIONS: dict[str, Any] = {
    "shared_gate": True,
    "moe_tp": None,
    "e_slots": None,
    "weight_dtypes": None,
}


def _moe_ew(g: Any, R: int) -> int:
    e_slots = int(g.options.get("e_slots", g.values.get("e_slots", 0)) or 0)
    moe_tp = bool(g.options.get("moe_tp", g.values.get("moe_tp", True)))
    _, _, _, ew = validate_moe_geometry(
        E=int(g.E),
        R=R,
        TOPK=int(g.TOPK),
        IS=int(g.IS),
        I=int(g.I),
        moe_tp=moe_tp,
        e_slots=e_slots,
    )
    return ew


MOE_GEOMETRY_METHODS: dict[str, Any] = {
    "ER": lambda g, R: int(g.E) // R,
    "ISR": lambda g, R: int(g.IS) // R,
    "IR": lambda g, R: (
        int(g.I) // R
        if bool(g.options.get("moe_tp", g.values.get("moe_tp", True)))
        else int(g.I)
    ),
    "EW": _moe_ew,
}


def validate_moe_options(options: Mapping[str, Any]) -> None:
    shared_gate = options.get("shared_gate", True)
    if not isinstance(shared_gate, bool) or not shared_gate:
        raise MegakernelConfigError(
            "MoEModule requires shared_gate=True (the kernel always gates the "
            "shared expert with sh_gate)"
        )
    moe_tp = options.get("moe_tp")
    if moe_tp is not None and not isinstance(moe_tp, bool):
        raise MegakernelConfigError(
            f"MoEModule moe_tp must be a bool or None, got {moe_tp!r}"
        )
    e_slots = options.get("e_slots")
    if e_slots is not None and (
        isinstance(e_slots, bool) or not isinstance(e_slots, int) or e_slots < 0
    ):
        raise MegakernelConfigError(
            f"MoEModule e_slots must be a non-negative int or None, got {e_slots!r}"
        )
    w_dt = normalize_weight_dtypes(
        options.get("weight_dtypes"),
        MOE_WEIGHT_NAMES,
        "MoEModule",
        MegakernelConfigError,
        fp4_allowed=MOE_FP4_WEIGHT_NAMES,
    )
    if w_dt["e13"] != w_dt["e2"]:
        raise MegakernelConfigError(
            "MoEModule e13 and e2 must share the same weight dtype, got "
            f"e13={w_dt['e13']!r}, e2={w_dt['e2']!r}"
        )


def resolve_moe_binding(
    cls: Any, binding: ModuleBinding, resolved: ResolvedModuleGeometry
) -> ResolvedModuleGeometry:
    vals = dict(resolved.values)
    validate_moe_options(binding.options)
    opts = {k: v for k, v in binding.options.items() if v is not None}
    opts["shared_gate"] = bool(opts.get("shared_gate", True))
    if "moe_tp" in opts:
        opts["moe_tp"] = bool(opts["moe_tp"])
    if "e_slots" in opts:
        opts["e_slots"] = int(opts["e_slots"])
    if "weight_dtypes" in opts:
        opts["weight_dtypes"] = normalize_weight_dtypes(
            opts["weight_dtypes"],
            MOE_WEIGHT_NAMES,
            "MoEModule",
            MegakernelConfigError,
            fp4_allowed=MOE_FP4_WEIGHT_NAMES,
        )
    vals.update(
        {
            "H": int(vals["hidden"]),
            "E": int(vals["experts"]),
            "TOPK": int(vals["top_k"]),
            "I": int(vals["inter"]),
            "IS": int(vals["shared_inter"]),
            "eps": float(vals["eps"]),
            "moe_tp": bool(opts.get("moe_tp", True)),
            "e_slots": int(opts.get("e_slots", 0)),
        }
    )
    vals.setdefault("zero_centered_norm", True)
    return ResolvedModuleGeometry(
        cls, binding.prefix, vals, opts, binding.rename, binding.transforms
    )


def moe_hf_params(
    prefix: str,
    geom: Any,
    *,
    shared_gate: bool = True,
    moe_tp: bool | None = None,
    weight_dtypes: Mapping[str, str] | None = None,
) -> list[HFParamDecl]:
    """Return canonical (unfused) HF parameter declarations for `MoEModule`."""
    p = f"{prefix}." if prefix else ""
    H, E, IS = int(geom.H), int(geom.E), int(geom.IS)
    inter_dim = int(geom.I)
    moe_tp = bool(geom.moe_tp) if moe_tp is None else bool(moe_tp)
    shard_e13 = -1 if moe_tp else 0
    shard_e2 = 1 if moe_tp else 0
    shard_e2_s = None if moe_tp else 0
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
    validate_moe_options({"shared_gate": shared_gate, "weight_dtypes": raw_wd})
    w_dt = normalize_weight_dtypes(
        raw_wd,
        MOE_WEIGHT_NAMES,
        "MoEModule",
        MegakernelConfigError,
        fp4_allowed=MOE_FP4_WEIGHT_NAMES,
    )
    if w_dt["e13"] == "fp4":
        raise MegakernelConfigError(
            "MoEModule fp4 experts have no HF parameter declarations; the "
            "runtime packs them from the requantized vLLM layer"
        )
    sh13_fp8 = w_dt["sh13"] == "fp8"
    sh2_fp8 = w_dt["sh2"] == "fp8"
    e13_fp8 = w_dt["e13"] == "fp8"
    e2_fp8 = w_dt["e2"] == "fp8"
    sh13_dt = FP8 if sh13_fp8 else BF16
    sh2_dt = FP8 if sh2_fp8 else BF16
    e13_dt = FP8 if e13_fp8 else BF16
    e2_dt = FP8 if e2_fp8 else BF16

    def _n(canon: str) -> str:
        return rename.get(canon, canon)

    def _sh_gu_pair(
        canon: str, hf_stem: str, order: int, aliases: tuple[VLLMAlias, ...] = ()
    ) -> list[HFParamDecl]:
        w_n, s_n = _n(canon), _n(f"{canon}_s")
        out = [
            HFParamDecl(
                name=w_n,
                hf_name=f"{p}shared_expert.{hf_stem}.weight",
                shape=(H, IS),
                hf_shape=(IS, H),
                dtype=sh13_dt,
                transform=ParamTransform(
                    fuse_into="sh13",
                    fuse_order=order,
                    fuse_axis=-1,
                    transpose=(1, 0),
                    quantize="fp8" if sh13_fp8 else None,
                    shard_axis=-1,
                ),
                vllm_aliases=aliases,
            ),
        ]
        if sh13_fp8:
            out.append(
                HFParamDecl(
                    name=s_n,
                    hf_name=f"{p}shared_expert.{hf_stem}.weight_scale_inv",
                    shape=(IS,),
                    hf_shape=(IS,),
                    dtype=F32,
                    transform=ParamTransform(
                        fuse_into="sh13_s",
                        fuse_order=order,
                        fuse_axis=-1,
                        scale_for=w_n,
                        shard_axis=-1,
                        small_field="sh13_s",
                    ),
                )
            )
        return out

    def _exp_gu_pair(
        canon: str, hf_stem: str, order: int, aliases: tuple[VLLMAlias, ...] = ()
    ) -> list[HFParamDecl]:
        w_n, s_n = _n(canon), _n(f"{canon}_s")
        out = [
            HFParamDecl(
                name=w_n,
                hf_name=f"{p}experts.{hf_stem}.weight",
                shape=(E, H, inter_dim),
                hf_shape=(E, inter_dim, H),
                dtype=e13_dt,
                transform=ParamTransform(
                    fuse_into="e13",
                    fuse_order=order,
                    fuse_axis=-1,
                    transpose=(0, 2, 1),
                    quantize="fp8" if e13_fp8 else None,
                    shard_axis=shard_e13,
                    expert_axis=0,
                ),
                vllm_aliases=aliases,
            ),
        ]
        if e13_fp8:
            out.append(
                HFParamDecl(
                    name=s_n,
                    hf_name=f"{p}experts.{hf_stem}.weight_scale_inv",
                    shape=(E, inter_dim),
                    hf_shape=(E, inter_dim),
                    dtype=F32,
                    transform=ParamTransform(
                        fuse_into="e13_s",
                        fuse_order=order,
                        fuse_axis=-1,
                        scale_for=w_n,
                        shard_axis=shard_e13,
                        expert_axis=0,
                    ),
                )
            )
        return out

    decls: list[HFParamDecl] = [
        HFParamDecl(
            name=_n("router"),
            hf_name=f"{p}gate.weight",
            shape=(H, E),
            hf_shape=(E, H),
            dtype=BF16,
            transform=ParamTransform(transpose=(1, 0), shard_axis=None),
            vllm_aliases=(
                VLLMAlias(
                    source=f"{p}_fused_gate_gu_fp8_weight",
                    targets=(_n("router"), _n("sh_gate_proj"), _n("sh_up_proj")),
                    scale_targets=(
                        (_n("sh_gate_proj_s"), _n("sh_up_proj_s")) if sh13_fp8 else ()
                    ),
                    scale_source=f"{p}_fused_gate_gu_fp8_scale",
                    shard_axis=-1,
                    already_sharded=False,
                    already_fp8=True,
                    flipped=True,
                ),
                VLLMAlias(
                    source=f"{p}gate.weight",
                    targets=(_n("router"),),
                    already_sharded=False,
                    already_fp8=False,
                    flipped=False,
                ),
            ),
            init=ParamInit(mean=0.0, std=0.1),
        ),
        HFParamDecl(
            name=_n("sh_gate"),
            hf_name=f"{p}shared_expert_gate.weight",
            shape=(H,),
            hf_shape=(1, H),
            dtype=F32,
            transform=ParamTransform(
                shard_axis=None, replicate_ranks=True, small_field="sh_gate"
            ),
            vllm_aliases=(
                VLLMAlias(
                    source=f"{p}_fused_se_gate_weight",
                    targets=(_n("sh_gate"),),
                    already_sharded=False,
                    already_fp8=False,
                    flipped=False,
                ),
                VLLMAlias(
                    source=f"{p}shared_expert_gate.weight",
                    targets=(_n("sh_gate"),),
                    already_sharded=False,
                    already_fp8=False,
                    flipped=False,
                ),
            ),
            init=ParamInit(mean=0.0, std=0.1),
        ),
    ]
    sh_gu_alias = (
        VLLMAlias(
            source=f"{p}shared_expert.gate_up_proj",
            targets=(_n("sh_gate_proj"), _n("sh_up_proj")),
            scale_targets=(
                (_n("sh_gate_proj_s"), _n("sh_up_proj_s")) if sh13_fp8 else ()
            ),
            scale_source=f"{p}shared_expert.gate_up_proj.weight_scale",
            shard_axis=-1,
            already_sharded=True,
            already_fp8=True,
            flipped=True,
        ),
    )
    e13_alias = (
        VLLMAlias(
            source=f"{p}experts.w13_weight",
            targets=(_n("e_gate_proj"), _n("e_up_proj")),
            scale_targets=(_n("e_gate_proj_s"), _n("e_up_proj_s")) if e13_fp8 else (),
            scale_source=f"{p}experts.w13_weight_scale",
            shard_axis=-1,
            already_sharded=True,
            already_fp8=True,
            flipped=True,
        ),
    )
    decls.extend(
        [
            *_sh_gu_pair("sh_gate_proj", "gate_proj", 0, sh_gu_alias),
            *_sh_gu_pair("sh_up_proj", "up_proj", 1),
            HFParamDecl(
                name=_n("sh2"),
                hf_name=f"{p}shared_expert.down_proj.weight",
                shape=(IS, H),
                hf_shape=(H, IS),
                dtype=sh2_dt,
                transform=ParamTransform(
                    transpose=(1, 0),
                    quantize="fp8" if sh2_fp8 else None,
                    shard_axis=0,
                ),
                vllm_aliases=(
                    VLLMAlias(
                        source=f"{p}_fused_se_down_fp8_weight",
                        targets=(_n("sh2"),),
                        scale_targets=(_n("sh2_s"),) if sh2_fp8 else (),
                        scale_source=f"{p}_fused_se_down_fp8_scale",
                        shard_axis=0,
                        already_sharded=False,
                        already_fp8=True,
                        flipped=True,
                    ),
                    VLLMAlias(
                        source=f"{p}shared_expert.down_proj",
                        targets=(_n("sh2"),),
                        scale_targets=(_n("sh2_s"),) if sh2_fp8 else (),
                        scale_source=f"{p}shared_expert.down_proj.weight_scale",
                        shard_axis=0,
                        already_sharded=True,
                        already_fp8=True,
                        flipped=True,
                    ),
                ),
            ),
        ]
    )
    if sh2_fp8:
        decls.append(
            HFParamDecl(
                name=_n("sh2_s"),
                hf_name=f"{p}shared_expert.down_proj.weight_scale_inv",
                shape=(H,),
                hf_shape=(H,),
                dtype=F32,
                transform=ParamTransform(
                    scale_for=_n("sh2"),
                    shard_axis=None,
                    replicate_ranks=True,
                    small_field="sh2_s",
                ),
            )
        )
    decls.extend(
        [
            *_exp_gu_pair("e_gate_proj", "gate_proj", 0, e13_alias),
            *_exp_gu_pair("e_up_proj", "up_proj", 1),
            HFParamDecl(
                name=_n("e2"),
                hf_name=f"{p}experts.down_proj.weight",
                shape=(E, inter_dim, H),
                hf_shape=(E, H, inter_dim),
                dtype=e2_dt,
                transform=ParamTransform(
                    transpose=(0, 2, 1),
                    quantize="fp8" if e2_fp8 else None,
                    shard_axis=shard_e2,
                    expert_axis=0,
                ),
                vllm_aliases=(
                    VLLMAlias(
                        source=f"{p}experts.w2_weight",
                        targets=(_n("e2"),),
                        scale_targets=(_n("e2_s"),) if e2_fp8 else (),
                        scale_source=f"{p}experts.w2_weight_scale",
                        shard_axis=1,
                        already_sharded=True,
                        already_fp8=True,
                        flipped=True,
                    ),
                ),
            ),
        ]
    )
    if e2_fp8:
        decls.append(
            HFParamDecl(
                name=_n("e2_s"),
                hf_name=f"{p}experts.down_proj.weight_scale_inv",
                shape=(E, H),
                hf_shape=(E, H),
                dtype=F32,
                transform=ParamTransform(
                    scale_for=_n("e2"),
                    shard_axis=shard_e2_s,
                    replicate_ranks=moe_tp,
                    expert_axis=0,
                ),
            )
        )
    return apply_decl_overrides(decls, geom)
